# Copyright 2025 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""ODS-oriented GeneratableOp specifications and dialect coverage scanner.

Inspired by MLIR-Forge / MLIR-Smith's GeneratableOpInterface, this module
decouples dialect operation specifications (supported element types, arity,
rank constraints, and emission templates across memref, hfusion, hivm, scf,
linalg, arith, math, and tensor) from the random program construction engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple


FLOAT_DTYPES: Tuple[str, ...] = ("f16", "f32", "bf16")
INT_DTYPES: Tuple[str, ...] = ("i8", "i16", "i32")
ALL_TENSOR_DTYPES: Tuple[str, ...] = ("f32", "f16", "bf16", "i32", "i16", "i8")

# Hardware-aligned tile sizes (32B / 512B multiples) and unaligned boundary sizes
# to stress PlanMemory, StrideAlign, AutoBlockify, and UB overflow retry policies.
ALIGNED_1D_SHAPES: Tuple[Tuple[int, ...], ...] = (
    (16,),
    (32,),
    (64,),
    (128,),
    (256,),
    (512,),
    (1024,),
    (2048,),
)
BOUNDARY_1D_SHAPES: Tuple[Tuple[int, ...], ...] = (
    (8,),
    (24,),
    (48,),
    (96,),
    (192,),
    (384,),
    (768,),
    (4096,),
)
ALIGNED_2D_SHAPES: Tuple[Tuple[int, ...], ...] = (
    (16, 16),
    (16, 32),
    (32, 16),
    (32, 32),
    (32, 64),
    (64, 32),
    (64, 64),
    (128, 64),
)

HFUSION_FLOAT_UNARY_FNS: Tuple[str, ...] = (
    "relu",
    "sqrt",
    "rsqrt",
    "rec",
    "tanh",
    "sin",
    "cos",
    "atan",
    "erf",
    "log2",
    "log1p",
    "exp2",
    "expm1",
)
HFUSION_INT_UNARY_FNS: Tuple[str, ...] = (
    "relu",
    "absi",
    "vnot",
)
HFUSION_FLOAT_BINARY_FNS: Tuple[str, ...] = (
    "minf",
    "maxf",
    "powf",
    "minnumf",
    "maxnumf",
)
HFUSION_INT_BINARY_FNS: Tuple[str, ...] = (
    "vor",
    "vand",
    "vxor",
)
HFUSION_ROUND_MODES: Tuple[str, ...] = (
    "rint",
    "round",
    "floor",
    "ceil",
    "trunc",
    "odd",
)

LINALG_BINARY_FNS: Tuple[str, ...] = (
    "add",
    "sub",
    "mul",
)
LINALG_FLOAT_UNARY_FNS: Tuple[str, ...] = (
    "exp",
    "log",
    "abs",
    "negf",
    "ceil",
    "floor",
)

HIVM_FLOAT_UNARY_OPS: Tuple[str, ...] = (
    "hivm.hir.vexp",
    "hivm.hir.vabs",
    "hivm.hir.vln",
    "hivm.hir.vrelu",
    "hivm.hir.vrsqrt",
    "hivm.hir.vsqrt",
    "hivm.hir.vtanh",
    "hivm.hir.vrec",
)
HIVM_INT_UNARY_OPS: Tuple[str, ...] = (
    "hivm.hir.vabs",
    "hivm.hir.vnot",
)
HIVM_COMMON_BINARY_OPS: Tuple[str, ...] = (
    "hivm.hir.vadd",
    "hivm.hir.vsub",
    "hivm.hir.vmul",
    "hivm.hir.vmax",
    "hivm.hir.vmin",
)
HIVM_BITWISE_BINARY_OPS: Tuple[str, ...] = (
    "hivm.hir.vor",
    "hivm.hir.vand",
    "hivm.hir.vxor",
)


def is_float_dtype(dtype: str) -> bool:
    """Return True if dtype is a floating-point MLIR element type."""
    return dtype in ("f16", "f32", "bf16", "f64", "f8E4M3FN", "f8E5M2")


def is_int_dtype(dtype: str) -> bool:
    """Return True if dtype is a signless integer MLIR element type."""
    return dtype in ("i1", "i8", "i16", "i32", "i64")


def format_shape(shape: Sequence[int]) -> str:
    """Format a tuple of dimensions as MLIR shape prefix (e.g. '32x64')."""
    return "x".join(str(d) for d in shape)


def format_tensor_type(shape: Sequence[int], dtype: str) -> str:
    """Format a ranked tensor type string."""
    if not shape:
        return f"tensor<{dtype}>"
    return f"tensor<{format_shape(shape)}x{dtype}>"


def format_memref_type(
    shape: Sequence[Optional[int]],
    dtype: str,
    strided: Optional[Tuple[Sequence[Optional[int]], Optional[int]]] = None,
    address_space: Optional[str] = None,
) -> str:
    """Format a ranked memref type string with optional layout and HIVM space."""
    dims = "x".join("?" if d is None else str(d) for d in shape)
    parts = [f"{dims}x{dtype}" if dims else dtype]
    if strided is not None:
        strides, offset = strided
        stride_str = ", ".join("?" if s is None else str(s) for s in strides)
        if offset is None:
            parts.append(f"strided<[{stride_str}], offset: ?>")
        elif offset != 0:
            parts.append(f"strided<[{stride_str}], offset: {offset}>")
        else:
            parts.append(f"strided<[{stride_str}]>")
    if address_space is not None:
        parts.append(f"#hivm.address_space<{address_space}>")
    return f"memref<{', '.join(parts)}>"


def zero_literal(dtype: str) -> str:
    """Return a valid zero scalar literal for the given MLIR element type."""
    if is_float_dtype(dtype):
        return "0.000000e+00"
    return "0"


def neutral_nonzero_literal(dtype: str, rng_choice: int = 1) -> str:
    """Return a non-zero finite scalar literal safe for denominators/exponents."""
    if is_float_dtype(dtype):
        palette = ("5.000000e-01", "1.000000e+00", "1.250000e+00", "2.000000e+00")
        return palette[rng_choice % len(palette)]
    palette_i = ("1", "2", "3", "5")
    return palette_i[rng_choice % len(palette_i)]


@dataclass(frozen=True)
class GeneratableOpSpec:
    """Declarative specification for a generatable MLIR operation.

    Mirrors MLIR-Forge's separation of language-specific puzzle pieces from
    the top-down block-filling engine.
    """

    op_name: str
    dialect: str
    arity: int
    allowed_dtypes: FrozenSet[str]
    min_rank: int = 1
    max_rank: int = 4
    weight: float = 1.0
    profiles: FrozenSet[str] = field(
        default_factory=lambda: frozenset({"ttadapter", "hfusion"})
    )
    tags: FrozenSet[str] = field(default_factory=frozenset)
    emitted_ops: FrozenSet[str] = field(default_factory=frozenset)

    def concrete_ops(self) -> FrozenSet[str]:
        """Return exact MLIR operation names emitted by this spec."""
        return self.emitted_ops if self.emitted_ops else frozenset({self.op_name})

    def supports(self, profile: str, dtype: str, rank: int) -> bool:
        """Check whether this operation is valid in the current type context."""
        return (
            profile in self.profiles
            and dtype in self.allowed_dtypes
            and self.min_rank <= rank <= self.max_rank
        )


ENVELOPE_EMITTED_OPS: FrozenSet[str] = frozenset(
    {
        "memref.alloc",
        "memref.copy",
        "memref.reinterpret_cast",
        "memref.subview",
        "bufferization.to_tensor",
        "bufferization.materialize_in_destination",
        "hivm.hir.load",
        "hivm.hir.store",
        "linalg.matmul",
        "linalg.fill",
        "tensor.empty",
        "tensor.extract_slice",
    }
)


def build_default_op_registry() -> List[GeneratableOpSpec]:
    """Construct the catalog of GeneratableOp specifications for BiShengIR."""
    floats = frozenset(FLOAT_DTYPES)
    f16_f32 = frozenset({"f16", "f32"})
    ints = frozenset(INT_DTYPES)
    all_dt = floats | ints
    tt_hf = frozenset({"ttadapter", "hfusion"})
    hivm_only = frozenset({"hivm"})

    specs: List[GeneratableOpSpec] = [
        # --- Arith / Math tensor elementwise ops (ttadapter & hfusion) ---
        GeneratableOpSpec("arith.addf", "arith", 2, floats, weight=2.0, profiles=tt_hf),
        GeneratableOpSpec("arith.subf", "arith", 2, floats, weight=1.6, profiles=tt_hf),
        GeneratableOpSpec("arith.mulf", "arith", 2, floats, weight=2.0, profiles=tt_hf),
        GeneratableOpSpec("arith.divf", "arith", 2, f16_f32, weight=1.0, profiles=tt_hf),
        GeneratableOpSpec("arith.maxnumf", "arith", 2, floats, weight=1.3, profiles=tt_hf),
        GeneratableOpSpec("arith.minnumf", "arith", 2, floats, weight=1.3, profiles=tt_hf),
        GeneratableOpSpec("arith.cmpf_select", "arith", 2, floats, weight=1.2, profiles=tt_hf, tags=frozenset({"cmp", "select"}), emitted_ops=frozenset({"arith.cmpf", "arith.select"})),
        GeneratableOpSpec("arith.addi", "arith", 2, ints, weight=2.0, profiles=tt_hf),
        GeneratableOpSpec("arith.subi", "arith", 2, ints, weight=1.6, profiles=tt_hf),
        GeneratableOpSpec("arith.muli", "arith", 2, frozenset({"i16", "i32"}), weight=1.5, profiles=tt_hf),
        GeneratableOpSpec("arith.andi", "arith", 2, ints, weight=1.2, profiles=tt_hf),
        GeneratableOpSpec("arith.ori", "arith", 2, ints, weight=1.2, profiles=tt_hf),
        GeneratableOpSpec("arith.xori", "arith", 2, ints, weight=1.2, profiles=tt_hf),
        GeneratableOpSpec("arith.maxsi", "arith", 2, ints, weight=1.2, profiles=tt_hf),
        GeneratableOpSpec("arith.minsi", "arith", 2, ints, weight=1.2, profiles=tt_hf),
        GeneratableOpSpec("arith.cmpi_select", "arith", 2, ints, weight=1.2, profiles=tt_hf, tags=frozenset({"cmp", "select"}), emitted_ops=frozenset({"arith.cmpi", "arith.select"})),
        GeneratableOpSpec("math.exp", "math", 1, f16_f32, weight=1.3, profiles=tt_hf),
        GeneratableOpSpec("math.exp2", "math", 1, f16_f32, weight=1.2, profiles=tt_hf),
        GeneratableOpSpec("math.absf", "math", 1, floats, weight=1.3, profiles=tt_hf),
        GeneratableOpSpec("math.sqrt", "math", 1, f16_f32, weight=1.0, profiles=tt_hf),
        GeneratableOpSpec("math.tanh", "math", 1, f16_f32, weight=1.0, profiles=tt_hf),
        # --- HFusion dialect structured & special ops ---
        GeneratableOpSpec("hfusion.elemwise_unary", "hfusion", 1, f16_f32 | frozenset({"i16", "i32"}), weight=2.2, profiles=tt_hf),
        GeneratableOpSpec("hfusion.elemwise_binary", "hfusion", 2, f16_f32 | ints, weight=2.2, profiles=tt_hf),
        GeneratableOpSpec("hfusion.cast_roundtrip", "hfusion", 1, floats, weight=1.4, profiles=tt_hf, tags=frozenset({"cast", "rtz"}), emitted_ops=frozenset({"hfusion.cast"})),
        GeneratableOpSpec("hfusion.isfinite_select", "hfusion", 2, floats, weight=1.1, profiles=tt_hf, tags=frozenset({"classify", "select"}), emitted_ops=frozenset({"hfusion.isfinite", "hfusion.select"})),
        # --- Linalg / Tensor structural & reduction ops ---
        GeneratableOpSpec("linalg.elemwise_binary", "linalg", 2, f16_f32 | frozenset({"i16", "i32"}), weight=1.8, profiles=tt_hf),
        GeneratableOpSpec("linalg.elemwise_unary", "linalg", 1, f16_f32, weight=1.4, profiles=tt_hf),
        GeneratableOpSpec("linalg.reduce_broadcast", "linalg", 1, f16_f32 | frozenset({"i32"}), min_rank=2, max_rank=3, weight=1.6, profiles=tt_hf, tags=frozenset({"reduce", "broadcast"}), emitted_ops=frozenset({"linalg.reduce", "linalg.broadcast"})),
        GeneratableOpSpec("linalg.transpose_pair", "linalg", 1, all_dt, min_rank=2, max_rank=3, weight=1.5, profiles=tt_hf, tags=frozenset({"transpose"}), emitted_ops=frozenset({"linalg.transpose"})),
        GeneratableOpSpec("tensor.reshape_roundtrip", "tensor", 1, all_dt, min_rank=1, max_rank=2, weight=1.3, profiles=tt_hf, tags=frozenset({"reshape"}), emitted_ops=frozenset({"tensor.reshape"})),
        # --- SCF structured control flow ops ---
        GeneratableOpSpec("scf.if_region", "scf", 2, all_dt, weight=1.2, profiles=tt_hf, tags=frozenset({"control_flow"}), emitted_ops=frozenset({"scf.if", "scf.yield"})),
        GeneratableOpSpec("scf.for_accum", "scf", 1, f16_f32 | frozenset({"i32"}), weight=1.1, profiles=tt_hf, tags=frozenset({"control_flow", "loop"}), emitted_ops=frozenset({"scf.for", "scf.yield"})),
        # --- HIVM dialect UB memref vector ops ---
        GeneratableOpSpec("hivm.hir.vadd", "hivm", 2, all_dt, weight=2.2, profiles=hivm_only),
        GeneratableOpSpec("hivm.hir.vsub", "hivm", 2, all_dt, weight=1.8, profiles=hivm_only),
        GeneratableOpSpec("hivm.hir.vmul", "hivm", 2, all_dt, weight=2.0, profiles=hivm_only),
        GeneratableOpSpec("hivm.hir.vmax", "hivm", 2, f16_f32 | frozenset({"i16", "i32"}), weight=1.5, profiles=hivm_only),
        GeneratableOpSpec("hivm.hir.vmin", "hivm", 2, f16_f32 | frozenset({"i16", "i32"}), weight=1.5, profiles=hivm_only),
        GeneratableOpSpec("hivm.hir.vor", "hivm", 2, ints, weight=1.2, profiles=hivm_only),
        GeneratableOpSpec("hivm.hir.vand", "hivm", 2, ints, weight=1.2, profiles=hivm_only),
        GeneratableOpSpec("hivm.hir.vxor", "hivm", 2, ints, weight=1.2, profiles=hivm_only),
        GeneratableOpSpec("hivm.hir.vexp", "hivm", 1, f16_f32, weight=1.6, profiles=hivm_only),
        GeneratableOpSpec("hivm.hir.vabs", "hivm", 1, f16_f32 | ints, weight=1.5, profiles=hivm_only),
        GeneratableOpSpec("hivm.hir.vrelu", "hivm", 1, f16_f32 | frozenset({"i32"}), weight=1.5, profiles=hivm_only),
        GeneratableOpSpec("hivm.hir.vsqrt", "hivm", 1, f16_f32, weight=1.2, profiles=hivm_only),
        GeneratableOpSpec("hivm.hir.vrec", "hivm", 1, f16_f32, weight=1.1, profiles=hivm_only),
        GeneratableOpSpec("hivm.hir.vnot", "hivm", 1, ints, weight=1.2, profiles=hivm_only),
    ]
    return specs


def covered_generator_ops(
    registry: Optional[Sequence[GeneratableOpSpec]] = None,
) -> Set[str]:
    """Return the exact set of MLIR operation names synthesized by the generator."""
    specs = registry if registry is not None else build_default_op_registry()
    ops: Set[str] = set(ENVELOPE_EMITTED_OPS)
    for spec in specs:
        ops.update(spec.concrete_ops())
    return ops


_TD_OP_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("hfusion", re.compile(r'HFusion_Op<\s*"([^"]+)"')),
    ("hivm.hir", re.compile(r'HIVM_[A-Za-z0-9_]*Op<\s*"([^"]+)"')),
    ("memref_ext", re.compile(r'MemRefExt_Op<\s*"([^"]+)"')),
)
_YAML_OP_NAME_RE = re.compile(
    r"^metadata:\s*!HFusionOpMetadata\s*\n\s+name:\s*([a-zA-Z0-9_]+)\s*$",
    re.MULTILINE,
)


def scan_ods_operations(repo_root: Path) -> Dict[str, Set[str]]:
    """Scan TableGen (.td) and YAML op definitions in the repository.

    Returns a dictionary mapping dialect namespace ('hfusion', 'hivm', etc.)
    to the set of defined full MLIR operation names (e.g. 'hfusion.cast',
    'hivm.hir.vadd').
    """
    dialect_root = repo_root / "bishengir" / "include" / "bishengir" / "Dialect"
    discovered: Dict[str, Set[str]] = {
        "hfusion": set(),
        "hivm": set(),
        "memref": {
            "memref.alloc",
            "memref.cast",
            "memref.copy",
            "memref.reinterpret_cast",
            "memref.subview",
        },
        "scf": {
            "scf.for",
            "scf.if",
            "scf.while",
            "scf.yield",
        },
    }
    if not dialect_root.is_dir():
        return discovered

    for td_file in dialect_root.rglob("*.td"):
        text = td_file.read_text(encoding="utf-8", errors="ignore")
        for prefix, pattern in _TD_OP_PATTERNS:
            for match in pattern.finditer(text):
                mnemonic = match.group(1)
                dialect_key = "hivm" if prefix == "hivm.hir" else prefix
                discovered.setdefault(dialect_key, set()).add(f"{prefix}.{mnemonic}")

    yaml_file = dialect_root / "HFusion" / "IR" / "HFusionNamedStructuredOps.yaml"
    if yaml_file.is_file():
        yaml_text = yaml_file.read_text(encoding="utf-8", errors="ignore")
        for match in _YAML_OP_NAME_RE.finditer(yaml_text):
            op_short = match.group(1)
            discovered["hfusion"].add(f"hfusion.{op_short}")

    return discovered
