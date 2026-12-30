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

"""MLIR-Forge-style random operation-chain and DAG generator for bishengir-compile.

Generates valid, type-safe MLIR modules targeting:
  1. `ttadapter` (Triton-Ascend adapter kernels compiled via
     `--enable-triton-kernel-compile --enable-hfusion-compile=true`), covering
     linear chains, multi-consumer diamond DAGs, masked GM<->UB subviews,
     outer `scf.for` tile loops, `scf.if` branches, and Cube+Vector (`mix`)
     `linalg.matmul` + vector chains.
  2. `hfusion` (direct HFusion/Linalg/SCF device entry kernels).
  3. `hivm` (direct HIVM UB/GM memref kernels with `hivm.hir.*` ops and `scf`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from .ods_specs import (
        ALIGNED_1D_SHAPES,
        ALIGNED_2D_SHAPES,
        ALL_TENSOR_DTYPES,
        BOUNDARY_1D_SHAPES,
        FLOAT_DTYPES,
        GeneratableOpSpec,
        HFUSION_FLOAT_BINARY_FNS,
        HFUSION_FLOAT_UNARY_FNS,
        HFUSION_INT_BINARY_FNS,
        HFUSION_INT_UNARY_FNS,
        HFUSION_ROUND_MODES,
        INT_DTYPES,
        LINALG_BINARY_FNS,
        LINALG_FLOAT_UNARY_FNS,
        build_default_op_registry,
        format_memref_type,
        format_shape,
        format_tensor_type,
        is_float_dtype,
        neutral_nonzero_literal,
        zero_literal,
    )
except ImportError:
    from ods_specs import (  # type: ignore[no-redef]
        ALIGNED_1D_SHAPES,
        ALIGNED_2D_SHAPES,
        ALL_TENSOR_DTYPES,
        BOUNDARY_1D_SHAPES,
        FLOAT_DTYPES,
        GeneratableOpSpec,
        HFUSION_FLOAT_BINARY_FNS,
        HFUSION_FLOAT_UNARY_FNS,
        HFUSION_INT_BINARY_FNS,
        HFUSION_INT_UNARY_FNS,
        HFUSION_ROUND_MODES,
        INT_DTYPES,
        LINALG_BINARY_FNS,
        LINALG_FLOAT_UNARY_FNS,
        build_default_op_registry,
        format_memref_type,
        format_shape,
        format_tensor_type,
        is_float_dtype,
        neutral_nonzero_literal,
        zero_literal,
    )


TTADAPTER_TOPOLOGIES: Tuple[str, ...] = (
    "vector_dag",
    "masked_tail_dag",
    "tiled_scf_for",
    "cube_vector_mix",
)


@dataclass
class GeneratorConfig:
    """Configuration controlling random MLIR module synthesis."""

    profile: str = "ttadapter"  # 'ttadapter' | 'hfusion' | 'hivm'
    min_chain_len: int = 4
    max_chain_len: int = 14
    max_region_depth: int = 2
    allow_unaligned_shapes: bool = True
    allow_control_flow: bool = True
    allow_cube_vector_mix: bool = True
    allowed_dtypes: Sequence[str] = ALL_TENSOR_DTYPES
    topology: Optional[str] = None


@dataclass
class GeneratedProgram:
    """A synthesized MLIR test module and its structural metadata."""

    mlir_text: str
    profile: str
    topology: str
    seed: int
    dtype: str
    shape: Tuple[int, ...]
    op_counts: Dict[str, int] = field(default_factory=dict)
    recommended_flags: List[str] = field(default_factory=list)


class _SSABuilder:
    """Helper managing unique SSA value names, indentation, and op histograms."""

    def __init__(self) -> None:
        self._counter = 0
        self.lines: List[str] = []
        self.op_counts: Dict[str, int] = {}

    def fresh(self, prefix: str = "v") -> str:
        name = f"%{prefix}{self._counter}"
        self._counter += 1
        return name

    def emit(self, line: str, indent: int = 2, op_tag: Optional[str] = None) -> None:
        pad = "  " * indent
        self.lines.append(f"{pad}{line}")
        if op_tag:
            self.op_counts[op_tag] = self.op_counts.get(op_tag, 0) + 1


class MLIRStressGenerator:
    """MLIR-Forge-inspired random IR generator oriented to memref/hivm/hfusion/scf."""

    def __init__(
        self,
        config: Optional[GeneratorConfig] = None,
        registry: Optional[Sequence[GeneratableOpSpec]] = None,
    ) -> None:
        self.config = config or GeneratorConfig()
        self.registry: List[GeneratableOpSpec] = list(
            registry if registry is not None else build_default_op_registry()
        )

    def generate(self, seed: int) -> GeneratedProgram:
        """Synthesize a complete MLIR program deterministically from `seed`."""
        rng = random.Random(seed)
        profile = self.config.profile
        if profile == "any":
            profile = rng.choice(["ttadapter", "ttadapter", "hfusion", "hivm"])

        if profile == "ttadapter":
            return self._generate_ttadapter(rng, seed)
        if profile == "hfusion":
            return self._generate_hfusion(rng, seed)
        if profile == "hivm":
            return self._generate_hivm(rng, seed)
        raise ValueError(f"Unsupported generator profile: {profile!r}")

    def _pick_dtype(self, rng: random.Random, candidates: Sequence[str]) -> str:
        allowed = [d for d in candidates if d in self.config.allowed_dtypes]
        if not allowed:
            allowed = list(candidates)
        return rng.choice(allowed)

    def _pick_shape_1d_or_2d(
        self, rng: random.Random, force_1d: bool = False
    ) -> Tuple[int, ...]:
        pool: List[Tuple[int, ...]] = list(ALIGNED_1D_SHAPES)
        if self.config.allow_unaligned_shapes:
            pool.extend(BOUNDARY_1D_SHAPES)
        if not force_1d:
            pool.extend(ALIGNED_2D_SHAPES)
        return rng.choice(pool)

    @staticmethod
    def _row_major_strides(shape: Sequence[int]) -> Tuple[int, ...]:
        strides = [1] * len(shape)
        running = 1
        for idx in range(len(shape) - 1, -1, -1):
            strides[idx] = running
            running *= shape[idx]
        return tuple(strides)

    def _sample_spec(
        self,
        rng: random.Random,
        profile: str,
        dtype: str,
        rank: int,
        depth: int,
    ) -> GeneratableOpSpec:
        eligible: List[GeneratableOpSpec] = []
        for spec in self.registry:
            if not spec.supports(profile, dtype, rank):
                continue
            if "control_flow" in spec.tags and (
                not self.config.allow_control_flow
                or depth >= self.config.max_region_depth
            ):
                continue
            eligible.append(spec)
        if not eligible:
            fallback_op = "arith.addf" if is_float_dtype(dtype) else "arith.addi"
            return GeneratableOpSpec(
                fallback_op, "arith", 2, frozenset({dtype})
            )
        weights = [s.weight for s in eligible]
        return rng.choices(eligible, weights=weights, k=1)[0]

    def _emit_tensor_step(
        self,
        b: _SSABuilder,
        rng: random.Random,
        spec: GeneratableOpSpec,
        pool: List[str],
        shape: Tuple[int, ...],
        dtype: str,
        indent: int,
        depth: int,
        profile: str,
    ) -> str:
        """Emit a single tensor-domain GeneratableOp and return its result SSA."""
        tensor_ty = format_tensor_type(shape, dtype)
        # Bias toward recent SSA values to form deep chains while occasionally
        # picking earlier values to create diamond/fan-out liveness intervals.
        if len(pool) >= 2 and rng.random() < 0.72:
            lhs = pool[-1]
            rhs = rng.choice(pool[:-1]) if rng.random() < 0.65 else pool[-2]
        else:
            lhs = rng.choice(pool)
            rhs = rng.choice(pool)

        op = spec.op_name

        if op in {
            "arith.addf",
            "arith.subf",
            "arith.mulf",
            "arith.maxnumf",
            "arith.minnumf",
            "arith.addi",
            "arith.subi",
            "arith.muli",
            "arith.andi",
            "arith.ori",
            "arith.xori",
            "arith.maxsi",
            "arith.minsi",
        }:
            res = b.fresh()
            b.emit(f"{res} = {op} {lhs}, {rhs} : {tensor_ty}", indent, op)
            return res

        if op == "arith.divf":
            lit = neutral_nonzero_literal(dtype, rng.randint(0, 3))
            denom = b.fresh("cst")
            b.emit(
                f"{denom} = arith.constant dense<{lit}> : {tensor_ty}",
                indent,
                "arith.constant",
            )
            res = b.fresh()
            b.emit(f"{res} = arith.divf {lhs}, {denom} : {tensor_ty}", indent, op)
            return res

        if op == "arith.cmpf_select":
            pred = rng.choice(["olt", "ole", "ogt", "oge", "oeq", "one"])
            cond = b.fresh("cmp")
            i1_ty = format_tensor_type(shape, "i1")
            b.emit(
                f"{cond} = arith.cmpf {pred}, {lhs}, {rhs} : {tensor_ty}",
                indent,
                "arith.cmpf",
            )
            res = b.fresh("sel")
            b.emit(
                f"{res} = arith.select {cond}, {lhs}, {rhs} : {i1_ty}, {tensor_ty}",
                indent,
                "arith.select",
            )
            return res

        if op == "arith.cmpi_select":
            pred = rng.choice(["slt", "sle", "sgt", "sge", "eq", "ne"])
            cond = b.fresh("cmp")
            i1_ty = format_tensor_type(shape, "i1")
            b.emit(
                f"{cond} = arith.cmpi {pred}, {lhs}, {rhs} : {tensor_ty}",
                indent,
                "arith.cmpi",
            )
            res = b.fresh("sel")
            b.emit(
                f"{res} = arith.select {cond}, {lhs}, {rhs} : {i1_ty}, {tensor_ty}",
                indent,
                "arith.select",
            )
            return res

        if op in {"math.exp", "math.exp2", "math.absf", "math.tanh"}:
            res = b.fresh()
            b.emit(f"{res} = {op} {lhs} : {tensor_ty}", indent, op)
            return res

        if op == "math.sqrt":
            abs_val = b.fresh("abs")
            b.emit(f"{abs_val} = math.absf {lhs} : {tensor_ty}", indent, "math.absf")
            res = b.fresh()
            b.emit(f"{res} = math.sqrt {abs_val} : {tensor_ty}", indent, op)
            return res

        if op == "hfusion.elemwise_unary":
            if is_float_dtype(dtype):
                fn = rng.choice(HFUSION_FLOAT_UNARY_FNS)
            elif dtype == "i32":
                fn = rng.choice(HFUSION_INT_UNARY_FNS)
            else:
                fn = rng.choice(tuple(f for f in HFUSION_INT_UNARY_FNS if f != "relu"))
            src = lhs
            if fn in {"sqrt", "rsqrt", "log2", "log1p"} and is_float_dtype(dtype):
                abs_v = b.fresh("pos")
                b.emit(f"{abs_v} = math.absf {lhs} : {tensor_ty}", indent, "math.absf")
                eps = b.fresh("eps")
                b.emit(
                    f"{eps} = arith.constant dense<1.000000e+00> : {tensor_ty}",
                    indent,
                    "arith.constant",
                )
                src = b.fresh("safe")
                b.emit(
                    f"{src} = arith.addf {abs_v}, {eps} : {tensor_ty}",
                    indent,
                    "arith.addf",
                )
            init = b.fresh("empty")
            b.emit(f"{init} = tensor.empty() : {tensor_ty}", indent, "tensor.empty")
            res = b.fresh("hfu")
            b.emit(
                f"{res} = hfusion.elemwise_unary {{fun = #hfusion.unary_fn<{fn}>}} "
                f"ins({src} : {tensor_ty}) outs({init} : {tensor_ty}) -> {tensor_ty}",
                indent,
                f"hfusion.elemwise_unary({fn})",
            )
            return res

        if op == "hfusion.elemwise_binary":
            fn = rng.choice(
                HFUSION_FLOAT_BINARY_FNS
                if is_float_dtype(dtype)
                else HFUSION_INT_BINARY_FNS
            )
            op_lhs, op_rhs = lhs, rhs
            if fn == "powf" and is_float_dtype(dtype):
                abs_v = b.fresh("base")
                b.emit(
                    f"{abs_v} = math.absf {lhs} : {tensor_ty}", indent, "math.absf"
                )
                op_lhs = abs_v
                exp_cst = b.fresh("exp")
                b.emit(
                    f"{exp_cst} = arith.constant dense<5.000000e-01> : {tensor_ty}",
                    indent,
                    "arith.constant",
                )
                op_rhs = exp_cst
            init = b.fresh("empty")
            b.emit(f"{init} = tensor.empty() : {tensor_ty}", indent, "tensor.empty")
            res = b.fresh("hfb")
            b.emit(
                f"{res} = hfusion.elemwise_binary {{fun = #hfusion.binary_fn<{fn}>}} "
                f"ins({op_lhs}, {op_rhs} : {tensor_ty}, {tensor_ty}) "
                f"outs({init} : {tensor_ty}) -> {tensor_ty}",
                indent,
                f"hfusion.elemwise_binary({fn})",
            )
            return res

        if op == "hfusion.cast_roundtrip":
            # Exercises narrowing/widening hfusion.cast including RTZ (trunc) workaround.
            mid_dtype = "f16" if dtype == "f32" else "f32"
            mid_ty = format_tensor_type(shape, mid_dtype)
            rm1 = rng.choice(HFUSION_ROUND_MODES)
            rm2 = rng.choice(("rint", "trunc"))
            init1 = b.fresh("cast_init")
            b.emit(f"{init1} = tensor.empty() : {mid_ty}", indent, "tensor.empty")
            mid = b.fresh("cast")
            b.emit(
                f"{mid} = hfusion.cast {{round_mode = #hfusion.round_mode<{rm1}>}} "
                f"ins({lhs} : {tensor_ty}) outs({init1} : {mid_ty}) -> {mid_ty}",
                indent,
                "hfusion.cast",
            )
            init2 = b.fresh("cast_init")
            b.emit(f"{init2} = tensor.empty() : {tensor_ty}", indent, "tensor.empty")
            res = b.fresh("cast")
            b.emit(
                f"{res} = hfusion.cast {{round_mode = #hfusion.round_mode<{rm2}>}} "
                f"ins({mid} : {mid_ty}) outs({init2} : {tensor_ty}) -> {tensor_ty}",
                indent,
                "hfusion.cast",
            )
            return res

        if op == "hfusion.isfinite_select":
            i1_ty = format_tensor_type(shape, "i1")
            mask = b.fresh("fin")
            b.emit(
                f"{mask} = hfusion.isfinite {lhs} : {tensor_ty} -> {i1_ty}",
                indent,
                "hfusion.isfinite",
            )
            init = b.fresh("sel_init")
            b.emit(f"{init} = tensor.empty() : {tensor_ty}", indent, "tensor.empty")
            res = b.fresh("hfsel")
            b.emit(
                f"{res} = hfusion.select "
                f"ins({mask}, {lhs}, {rhs} : {i1_ty}, {tensor_ty}, {tensor_ty}) "
                f"outs({init} : {tensor_ty}) -> {tensor_ty}",
                indent,
                "hfusion.select",
            )
            return res

        if op == "linalg.elemwise_binary":
            fn = rng.choice(LINALG_BINARY_FNS)
            init = b.fresh("empty")
            b.emit(f"{init} = tensor.empty() : {tensor_ty}", indent, "tensor.empty")
            res = b.fresh("lnb")
            b.emit(
                f"{res} = linalg.elemwise_binary {{fun = #linalg.binary_fn<{fn}>}} "
                f"ins({lhs}, {rhs} : {tensor_ty}, {tensor_ty}) "
                f"outs({init} : {tensor_ty}) -> {tensor_ty}",
                indent,
                f"linalg.elemwise_binary({fn})",
            )
            return res

        if op == "linalg.elemwise_unary":
            fn = rng.choice(LINALG_FLOAT_UNARY_FNS)
            src = lhs
            if fn == "log":
                abs_v = b.fresh("pos")
                b.emit(f"{abs_v} = math.absf {lhs} : {tensor_ty}", indent, "math.absf")
                one = b.fresh("one")
                b.emit(
                    f"{one} = arith.constant dense<1.000000e+00> : {tensor_ty}",
                    indent,
                    "arith.constant",
                )
                src = b.fresh("safe")
                b.emit(
                    f"{src} = arith.addf {abs_v}, {one} : {tensor_ty}",
                    indent,
                    "arith.addf",
                )
            init = b.fresh("empty")
            b.emit(f"{init} = tensor.empty() : {tensor_ty}", indent, "tensor.empty")
            res = b.fresh("lnu")
            b.emit(
                f"{res} = linalg.elemwise_unary {{fun = #linalg.unary_fn<{fn}>}} "
                f"ins({src} : {tensor_ty}) outs({init} : {tensor_ty}) -> {tensor_ty}",
                indent,
                f"linalg.elemwise_unary({fn})",
            )
            return res

        if op == "linalg.reduce_broadcast" and len(shape) >= 2:
            red_dim = len(shape) - 1
            red_shape = tuple(d for i, d in enumerate(shape) if i != red_dim)
            red_ty = format_tensor_type(red_shape, dtype)
            red_empty = b.fresh("red_empty")
            b.emit(f"{red_empty} = tensor.empty() : {red_ty}", indent, "tensor.empty")
            zero_cst = b.fresh("zero")
            b.emit(
                f"{zero_cst} = arith.constant {zero_literal(dtype)} : {dtype}",
                indent,
                "arith.constant",
            )
            red_init = b.fresh("red_init")
            b.emit(
                f"{red_init} = linalg.fill ins({zero_cst} : {dtype}) "
                f"outs({red_empty} : {red_ty}) -> {red_ty}",
                indent,
                "linalg.fill",
            )
            comb_op = (
                rng.choice(["arith.addf", "arith.maxnumf"])
                if is_float_dtype(dtype)
                else "arith.addi"
            )
            reduced = b.fresh("red")
            in_arg = b.fresh("in_elem")
            acc_arg = b.fresh("acc_elem")
            comb_val = b.fresh("comb")
            b.emit(
                f"{reduced} = linalg.reduce ins({lhs} : {tensor_ty}) "
                f"outs({red_init} : {red_ty}) dimensions = [{red_dim}]",
                indent,
                "linalg.reduce",
            )
            b.emit(f"({in_arg}: {dtype}, {acc_arg}: {dtype}) {{", indent + 1)
            b.emit(
                f"{comb_val} = {comb_op} {in_arg}, {acc_arg} : {dtype}",
                indent + 2,
                comb_op,
            )
            b.emit(f"linalg.yield {comb_val} : {dtype}", indent + 2)
            b.emit("}", indent + 1)

            brc_init = b.fresh("brc_empty")
            b.emit(
                f"{brc_init} = tensor.empty() : {tensor_ty}", indent, "tensor.empty"
            )
            brc = b.fresh("brc")
            b.emit(
                f"{brc} = linalg.broadcast ins({reduced} : {red_ty}) "
                f"outs({brc_init} : {tensor_ty}) dimensions = [{red_dim}]",
                indent,
                "linalg.broadcast",
            )
            return brc

        if op == "linalg.transpose_pair" and len(shape) == 2:
            trans_shape = (shape[1], shape[0])
            trans_ty = format_tensor_type(trans_shape, dtype)
            t_init1 = b.fresh("tr_empty")
            b.emit(f"{t_init1} = tensor.empty() : {trans_ty}", indent, "tensor.empty")
            tr1 = b.fresh("tr")
            b.emit(
                f"{tr1} = linalg.transpose ins({lhs} : {tensor_ty}) "
                f"outs({t_init1} : {trans_ty}) permutation = [1, 0]",
                indent,
                "linalg.transpose",
            )
            t_init2 = b.fresh("tr_empty")
            b.emit(
                f"{t_init2} = tensor.empty() : {tensor_ty}", indent, "tensor.empty"
            )
            tr2 = b.fresh("tr")
            b.emit(
                f"{tr2} = linalg.transpose ins({tr1} : {trans_ty}) "
                f"outs({t_init2} : {tensor_ty}) permutation = [1, 0]",
                indent,
                "linalg.transpose",
            )
            return tr2

        if op == "tensor.reshape_roundtrip":
            numel = math.prod(shape)
            if len(shape) == 1 and numel >= 16 and numel % 8 == 0:
                alt_shape = (numel // 8, 8)
            elif len(shape) == 2:
                alt_shape = (numel,)
            else:
                alt_shape = None
            if alt_shape is not None:
                alt_ty = format_tensor_type(alt_shape, dtype)
                s1 = b.fresh("shp")
                s1_vals = ", ".join(str(d) for d in alt_shape)
                s1_ty = f"tensor<{len(alt_shape)}xi64>"
                if len(alt_shape) == 1:
                    b.emit(
                        f"{s1} = arith.constant dense<{alt_shape[0]}> : {s1_ty}",
                        indent,
                        "arith.constant",
                    )
                else:
                    b.emit(
                        f"{s1} = arith.constant dense<[{s1_vals}]> : {s1_ty}",
                        indent,
                        "arith.constant",
                    )
                r1 = b.fresh("rsh")
                b.emit(
                    f"{r1} = tensor.reshape {lhs}({s1}) : ({tensor_ty}, {s1_ty}) -> {alt_ty}",
                    indent,
                    "tensor.reshape",
                )
                # Perform an elementwise op in the reshaped domain so it isn't trivially folded away.
                mid_op = "arith.addf" if is_float_dtype(dtype) else "arith.addi"
                r1_op = b.fresh("rsh_op")
                b.emit(
                    f"{r1_op} = {mid_op} {r1}, {r1} : {alt_ty}",
                    indent,
                    mid_op,
                )
                s2 = b.fresh("shp")
                s2_vals = ", ".join(str(d) for d in shape)
                s2_ty = f"tensor<{len(shape)}xi64>"
                if len(shape) == 1:
                    b.emit(
                        f"{s2} = arith.constant dense<{shape[0]}> : {s2_ty}",
                        indent,
                        "arith.constant",
                    )
                else:
                    b.emit(
                        f"{s2} = arith.constant dense<[{s2_vals}]> : {s2_ty}",
                        indent,
                        "arith.constant",
                    )
                r2 = b.fresh("rsh")
                b.emit(
                    f"{r2} = tensor.reshape {r1_op}({s2}) : ({alt_ty}, {s2_ty}) -> {tensor_ty}",
                    indent,
                    "tensor.reshape",
                )
                return r2

        if op == "scf.if_region":
            c_lhs = b.fresh("c_if")
            c_rhs = b.fresh("c_if")
            b.emit(
                f"{c_lhs} = arith.constant {rng.randint(1, 8)} : i32",
                indent,
                "arith.constant",
            )
            b.emit(
                f"{c_rhs} = arith.constant {rng.randint(1, 8)} : i32",
                indent,
                "arith.constant",
            )
            cond = b.fresh("cond")
            b.emit(
                f"{cond} = arith.cmpi slt, {c_lhs}, {c_rhs} : i32",
                indent,
                "arith.cmpi",
            )
            if_res = b.fresh("if_res")
            b.emit(
                f"{if_res} = scf.if {cond} -> ({tensor_ty}) {{",
                indent,
                "scf.if",
            )
            then_spec = self._sample_spec(
                rng, profile, dtype, len(shape), depth + 1
            )
            then_v = self._emit_tensor_step(
                b, rng, then_spec, [lhs, rhs], shape, dtype, indent + 1, depth + 1, profile
            )
            b.emit(f"scf.yield {then_v} : {tensor_ty}", indent + 1, "scf.yield")
            b.emit("} else {", indent)
            else_spec = self._sample_spec(
                rng, profile, dtype, len(shape), depth + 1
            )
            else_v = self._emit_tensor_step(
                b, rng, else_spec, [rhs, lhs], shape, dtype, indent + 1, depth + 1, profile
            )
            b.emit(f"scf.yield {else_v} : {tensor_ty}", indent + 1, "scf.yield")
            b.emit("}", indent)
            return if_res

        if op == "scf.for_accum":
            lb = b.fresh("lb")
            ub = b.fresh("ub")
            st = b.fresh("st")
            trips = rng.choice([2, 3, 4])
            b.emit(f"{lb} = arith.constant 0 : i32", indent, "arith.constant")
            b.emit(f"{ub} = arith.constant {trips} : i32", indent, "arith.constant")
            b.emit(f"{st} = arith.constant 1 : i32", indent, "arith.constant")
            iv = b.fresh("iv")
            acc = b.fresh("acc")
            loop_res = b.fresh("for_res")
            b.emit(
                f"{loop_res} = scf.for {iv} = {lb} to {ub} step {st} "
                f"iter_args({acc} = {lhs}) -> ({tensor_ty}) : i32 {{",
                indent,
                "scf.for",
            )
            inner_spec = self._sample_spec(
                rng, profile, dtype, len(shape), depth + 1
            )
            step_val = self._emit_tensor_step(
                b,
                rng,
                inner_spec,
                [acc, rhs],
                shape,
                dtype,
                indent + 1,
                depth + 1,
                profile,
            )
            b.emit(f"scf.yield {step_val} : {tensor_ty}", indent + 1, "scf.yield")
            b.emit("}", indent)
            return loop_res

        # Default safe fallback
        fallback = "arith.addf" if is_float_dtype(dtype) else "arith.addi"
        res = b.fresh()
        b.emit(f"{res} = {fallback} {lhs}, {rhs} : {tensor_ty}", indent, fallback)
        return res

    def _emit_tensor_chain(
        self,
        b: _SSABuilder,
        rng: random.Random,
        inputs: Sequence[str],
        shape: Tuple[int, ...],
        dtype: str,
        indent: int,
        profile: str,
        chain_len: Optional[int] = None,
    ) -> str:
        """Emit a multi-operation tensor DAG/chain and return its final value."""
        pool = list(inputs)
        steps = chain_len or rng.randint(
            self.config.min_chain_len, self.config.max_chain_len
        )
        for _ in range(steps):
            spec = self._sample_spec(
                rng, profile=profile, dtype=dtype, rank=len(shape), depth=0
            )
            val = self._emit_tensor_step(
                b, rng, spec, pool, shape, dtype, indent=indent, depth=0, profile=profile
            )
            pool.append(val)
        return pool[-1]

    def _generate_ttadapter(self, rng: random.Random, seed: int) -> GeneratedProgram:
        """Generate a Triton-Adapter (.ttadapter) MLIR module for bishengir-compile."""
        allowed_topos = list(TTADAPTER_TOPOLOGIES)
        if not self.config.allow_cube_vector_mix:
            allowed_topos.remove("cube_vector_mix")
        if not self.config.allow_control_flow and "tiled_scf_for" in allowed_topos:
            allowed_topos.remove("tiled_scf_for")

        topology = self.config.topology or rng.choice(allowed_topos)
        if topology == "cube_vector_mix":
            return self._generate_ttadapter_cube_vector_mix(rng, seed)
        if topology == "tiled_scf_for":
            return self._generate_ttadapter_tiled_loop(rng, seed)
        if topology == "masked_tail_dag":
            return self._generate_ttadapter_masked_1d(rng, seed)
        return self._generate_ttadapter_vector_dag(rng, seed)

    def _generate_ttadapter_vector_dag(
        self, rng: random.Random, seed: int
    ) -> GeneratedProgram:
        b = _SSABuilder()
        dtype = self._pick_dtype(rng, ALL_TENSOR_DTYPES)
        shape = self._pick_shape_1d_or_2d(rng, force_1d=False)
        strides = self._row_major_strides(shape)
        numel = math.prod(shape)
        num_inputs = rng.choice([2, 3])

        gm_dyn_ty = format_memref_type((None,), dtype)
        gm_view_ty = format_memref_type(shape, dtype, strided=(strides, None))
        ub_ty = format_memref_type(shape, dtype)
        tensor_ty = format_tensor_type(shape, dtype)

        args = ["%lock: memref<?xi8>", "%workspace: memref<?xi8>"]
        for i in range(num_inputs):
            args.append(f"%in{i}: {gm_dyn_ty} {{tt.divisibility = 16 : i32}}")
        args.append(f"%out0: {gm_dyn_ty} {{tt.divisibility = 16 : i32}}")
        args.extend(
            [
                "%n_elems: i32 {tt.divisibility = 16 : i32}",
                "%gx: i32",
                "%gy: i32",
                "%gz: i32",
                "%pid_x: i32",
                "%pid_y: i32",
                "%pid_z: i32",
            ]
        )

        b.emit("module {", indent=0)
        b.emit(
            f"func.func @ttadapter_vec_dag_{seed}({', '.join(args)}) "
            'attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, '
            'global_kernel = "local", mix_mode = "aiv"} {',
            indent=1,
        )

        c_tile = b.fresh("c_tile")
        b.emit(
            f"{c_tile} = arith.constant {numel} : i32",
            indent=2,
            op_tag="arith.constant",
        )
        off_i32 = b.fresh("off_i32")
        b.emit(
            f"{off_i32} = arith.muli %pid_x, {c_tile} : i32",
            indent=2,
            op_tag="arith.muli",
        )
        off_idx = b.fresh("off")
        b.emit(
            f"{off_idx} = arith.index_cast {off_i32} : i32 to index",
            indent=2,
            op_tag="arith.index_cast",
        )

        sizes_str = ", ".join(str(d) for d in shape)
        strides_str = ", ".join(str(s) for s in strides)
        loaded_tensors: List[str] = []
        for i in range(num_inputs):
            rc = b.fresh("rc_in")
            b.emit(
                f"{rc} = memref.reinterpret_cast %in{i} to offset: [{off_idx}], "
                f"sizes: [{sizes_str}], strides: [{strides_str}] : "
                f"{gm_dyn_ty} to {gm_view_ty}",
                indent=2,
                op_tag="memref.reinterpret_cast",
            )
            ub = b.fresh("ub")
            b.emit(
                f"{ub} = memref.alloc() : {ub_ty}",
                indent=2,
                op_tag="memref.alloc",
            )
            b.emit(
                f"memref.copy {rc}, {ub} : {gm_view_ty} to {ub_ty}",
                indent=2,
                op_tag="memref.copy",
            )
            t_in = b.fresh("t_in")
            b.emit(
                f"{t_in} = bufferization.to_tensor {ub} restrict writable : {ub_ty}",
                indent=2,
                op_tag="bufferization.to_tensor",
            )
            loaded_tensors.append(t_in)

        final_tensor = self._emit_tensor_chain(
            b, rng, loaded_tensors, shape, dtype, indent=2, profile="ttadapter"
        )

        rc_out = b.fresh("rc_out")
        b.emit(
            f"{rc_out} = memref.reinterpret_cast %out0 to offset: [{off_idx}], "
            f"sizes: [{sizes_str}], strides: [{strides_str}] : "
            f"{gm_dyn_ty} to {gm_view_ty}",
            indent=2,
            op_tag="memref.reinterpret_cast",
        )
        b.emit(
            f"bufferization.materialize_in_destination {final_tensor} "
            f"in writable {rc_out} : ({tensor_ty}, {gm_view_ty}) -> ()",
            indent=2,
            op_tag="bufferization.materialize_in_destination",
        )
        b.emit("return", indent=2, op_tag="func.return")
        b.emit("}", indent=1)
        b.emit("}", indent=0)

        return GeneratedProgram(
            mlir_text="\n".join(b.lines) + "\n",
            profile="ttadapter",
            topology="vector_dag",
            seed=seed,
            dtype=dtype,
            shape=shape,
            op_counts=b.op_counts,
            recommended_flags=[
                "--enable-hfusion-compile=true",
                "--enable-hivm-compile=true",
                "--enable-triton-kernel-compile=true",
            ],
        )

    def _generate_ttadapter_masked_1d(
        self, rng: random.Random, seed: int
    ) -> GeneratedProgram:
        """Generate a 1D dynamic tail-masked ttadapter kernel (subview + scf.if fill)."""
        b = _SSABuilder()
        dtype = self._pick_dtype(rng, ("f32", "f16", "bf16", "i32", "i16"))
        shape = self._pick_shape_1d_or_2d(rng, force_1d=True)
        tile = shape[0]
        num_inputs = rng.choice([2, 3])

        gm_dyn_ty = format_memref_type((None,), dtype)
        gm_view_ty = format_memref_type((tile,), dtype, strided=((1,), None))
        gm_sub_ty = format_memref_type((None,), dtype, strided=((1,), None))
        ub_ty = format_memref_type((tile,), dtype)
        ub_sub_ty = format_memref_type((None,), dtype, strided=((1,), 0))
        tensor_ty = format_tensor_type((tile,), dtype)
        dyn_tensor_ty = f"tensor<?x{dtype}>"

        args = []
        for i in range(num_inputs):
            args.append(f"%in{i}: {gm_dyn_ty} {{tt.divisibility = 16 : i32}}")
        args.append(f"%out0: {gm_dyn_ty} {{tt.divisibility = 16 : i32}}")
        args.extend(
            [
                "%n_elems: i32 {tt.divisibility = 16 : i32}",
                "%gx: i32",
                "%gy: i32",
                "%gz: i32",
                "%pid_x: i32",
                "%pid_y: i32",
                "%pid_z: i32",
            ]
        )

        b.emit("module {", indent=0)
        b.emit(
            f"func.func @ttadapter_masked_{seed}({', '.join(args)}) "
            'attributes {global_kernel = "local"} {',
            indent=1,
        )

        c_tile_idx = b.fresh("c_tile")
        c_tile_i32 = b.fresh("c_tile_i32")
        c_zero = b.fresh("zero")
        b.emit(
            f"{c_tile_idx} = arith.constant {tile} : index",
            indent=2,
            op_tag="arith.constant",
        )
        b.emit(
            f"{c_tile_i32} = arith.constant {tile} : i32",
            indent=2,
            op_tag="arith.constant",
        )
        b.emit(
            f"{c_zero} = arith.constant {zero_literal(dtype)} : {dtype}",
            indent=2,
            op_tag="arith.constant",
        )

        off_i32 = b.fresh("off_i32")
        off_idx = b.fresh("off")
        end_idx = b.fresh("end")
        n_idx = b.fresh("n_idx")
        clamped_hi = b.fresh("hi")
        clamped = b.fresh("clamped")
        valid_len = b.fresh("valid")
        is_partial = b.fresh("partial")

        b.emit(
            f"{off_i32} = arith.muli %pid_x, {c_tile_i32} : i32",
            indent=2,
            op_tag="arith.muli",
        )
        b.emit(
            f"{off_idx} = arith.index_cast {off_i32} : i32 to index",
            indent=2,
            op_tag="arith.index_cast",
        )
        b.emit(
            f"{end_idx} = arith.addi {off_idx}, {c_tile_idx} : index",
            indent=2,
            op_tag="arith.addi",
        )
        b.emit(
            f"{n_idx} = arith.index_cast %n_elems : i32 to index",
            indent=2,
            op_tag="arith.index_cast",
        )
        b.emit(
            f"{clamped_hi} = arith.maxsi {off_idx}, {n_idx} : index",
            indent=2,
            op_tag="arith.maxsi",
        )
        b.emit(
            f"{clamped} = arith.minsi {end_idx}, {clamped_hi} : index",
            indent=2,
            op_tag="arith.minsi",
        )
        b.emit(
            f"{valid_len} = arith.subi {clamped}, {off_idx} : index",
            indent=2,
            op_tag="arith.subi",
        )
        b.emit(
            f"{is_partial} = arith.cmpi slt, {valid_len}, {c_tile_idx} : index",
            indent=2,
            op_tag="arith.cmpi",
        )

        loaded: List[str] = []
        for i in range(num_inputs):
            rc = b.fresh("rc")
            ub = b.fresh("ub")
            b.emit(
                f"{rc} = memref.reinterpret_cast %in{i} to offset: [{off_idx}], "
                f"sizes: [{tile}], strides: [1] : {gm_dyn_ty} to {gm_view_ty}",
                indent=2,
                op_tag="memref.reinterpret_cast",
            )
            b.emit(f"{ub} = memref.alloc() : {ub_ty}", indent=2, op_tag="memref.alloc")
            if self.config.allow_control_flow:
                b.emit(f"scf.if {is_partial} {{", indent=2, op_tag="scf.if")
                b.emit(
                    f"linalg.fill ins({c_zero} : {dtype}) outs({ub} : {ub_ty})",
                    indent=3,
                    op_tag="linalg.fill",
                )
                b.emit("}", indent=2)
            sv_gm = b.fresh("sv_gm")
            sv_ub = b.fresh("sv_ub")
            b.emit(
                f"{sv_gm} = memref.subview {rc}[0] [{valid_len}] [1] : "
                f"{gm_view_ty} to {gm_sub_ty}",
                indent=2,
                op_tag="memref.subview",
            )
            b.emit(
                f"{sv_ub} = memref.subview {ub}[0] [{valid_len}] [1] : "
                f"{ub_ty} to {ub_sub_ty}",
                indent=2,
                op_tag="memref.subview",
            )
            b.emit(
                f"memref.copy {sv_gm}, {sv_ub} : {gm_sub_ty} to {ub_sub_ty}",
                indent=2,
                op_tag="memref.copy",
            )
            t_in = b.fresh("t_in")
            b.emit(
                f"{t_in} = bufferization.to_tensor {ub} restrict writable : {ub_ty}",
                indent=2,
                op_tag="bufferization.to_tensor",
            )
            loaded.append(t_in)

        final_tensor = self._emit_tensor_chain(
            b, rng, loaded, shape, dtype, indent=2, profile="ttadapter"
        )

        rc_out = b.fresh("rc_out")
        b.emit(
            f"{rc_out} = memref.reinterpret_cast %out0 to offset: [{off_idx}], "
            f"sizes: [{tile}], strides: [1] : {gm_dyn_ty} to {gm_view_ty}",
            indent=2,
            op_tag="memref.reinterpret_cast",
        )
        extracted = b.fresh("slice")
        b.emit(
            f"{extracted} = tensor.extract_slice {final_tensor}[0] [{valid_len}] [1] : "
            f"{tensor_ty} to {dyn_tensor_ty}",
            indent=2,
            op_tag="tensor.extract_slice",
        )
        sv_out = b.fresh("sv_out")
        b.emit(
            f"{sv_out} = memref.subview {rc_out}[0] [{valid_len}] [1] : "
            f"{gm_view_ty} to {gm_sub_ty}",
            indent=2,
            op_tag="memref.subview",
        )
        b.emit(
            f"bufferization.materialize_in_destination {extracted} "
            f"in writable {sv_out} : ({dyn_tensor_ty}, {gm_sub_ty}) -> ()",
            indent=2,
            op_tag="bufferization.materialize_in_destination",
        )
        b.emit("return", indent=2, op_tag="func.return")
        b.emit("}", indent=1)
        b.emit("}", indent=0)

        return GeneratedProgram(
            mlir_text="\n".join(b.lines) + "\n",
            profile="ttadapter",
            topology="masked_tail_dag",
            seed=seed,
            dtype=dtype,
            shape=shape,
            op_counts=b.op_counts,
            recommended_flags=[
                "--enable-hfusion-compile=true",
                "--enable-hivm-compile=true",
                "--enable-triton-kernel-compile=true",
            ],
        )

    def _generate_ttadapter_tiled_loop(
        self, rng: random.Random, seed: int
    ) -> GeneratedProgram:
        """Generate a ttadapter kernel with an outer scf.for tile-stepping loop."""
        b = _SSABuilder()
        dtype = self._pick_dtype(rng, ALL_TENSOR_DTYPES)
        shape = rng.choice(ALIGNED_1D_SHAPES[:6])
        tile = shape[0]
        trips = rng.choice([2, 4, 8])

        gm_dyn_ty = format_memref_type((None,), dtype)
        gm_view_ty = format_memref_type((tile,), dtype, strided=((1,), None))
        ub_ty = format_memref_type((tile,), dtype)
        tensor_ty = format_tensor_type((tile,), dtype)

        b.emit("module {", indent=0)
        b.emit(
            f"func.func @ttadapter_loop_{seed}("
            "%workspace: memref<?xi8>, "
            f"%in0: {gm_dyn_ty} {{tt.divisibility = 16 : i32}}, "
            f"%in1: {gm_dyn_ty} {{tt.divisibility = 16 : i32}}, "
            f"%out0: {gm_dyn_ty} {{tt.divisibility = 16 : i32}}, "
            "%gx: i32, %gy: i32, %gz: i32, %pid_x: i32, %pid_y: i32, %pid_z: i32) "
            'attributes {WorkspaceArgIdx = 0 : i64, global_kernel = "local", mix_mode = "aiv"} {',
            indent=1,
        )

        c0 = b.fresh("c0")
        c1 = b.fresh("c1")
        c_trips = b.fresh("c_trips")
        c_tile = b.fresh("c_tile")
        c_block = b.fresh("c_blk")
        base_off = b.fresh("base")
        b.emit(f"{c0} = arith.constant 0 : i32", indent=2, op_tag="arith.constant")
        b.emit(f"{c1} = arith.constant 1 : i32", indent=2, op_tag="arith.constant")
        b.emit(
            f"{c_trips} = arith.constant {trips} : i32",
            indent=2,
            op_tag="arith.constant",
        )
        b.emit(
            f"{c_tile} = arith.constant {tile} : i32", indent=2, op_tag="arith.constant"
        )
        b.emit(
            f"{c_block} = arith.constant {tile * trips} : i32",
            indent=2,
            op_tag="arith.constant",
        )
        b.emit(
            f"{base_off} = arith.muli %pid_x, {c_block} : i32",
            indent=2,
            op_tag="arith.muli",
        )

        iv = b.fresh("iv")
        b.emit(
            f"scf.for {iv} = {c0} to {c_trips} step {c1} : i32 {{",
            indent=2,
            op_tag="scf.for",
        )
        step_off = b.fresh("step_off")
        cur_off = b.fresh("cur_off")
        idx_off = b.fresh("idx")
        b.emit(
            f"{step_off} = arith.muli {iv}, {c_tile} : i32",
            indent=3,
            op_tag="arith.muli",
        )
        b.emit(
            f"{cur_off} = arith.addi {base_off}, {step_off} : i32",
            indent=3,
            op_tag="arith.addi",
        )
        b.emit(
            f"{idx_off} = arith.index_cast {cur_off} : i32 to index",
            indent=3,
            op_tag="arith.index_cast",
        )

        loaded: List[str] = []
        for i in range(2):
            rc = b.fresh("rc")
            ub = b.fresh("ub")
            t_in = b.fresh("t")
            b.emit(
                f"{rc} = memref.reinterpret_cast %in{i} to offset: [{idx_off}], "
                f"sizes: [{tile}], strides: [1] : {gm_dyn_ty} to {gm_view_ty}",
                indent=3,
                op_tag="memref.reinterpret_cast",
            )
            b.emit(f"{ub} = memref.alloc() : {ub_ty}", indent=3, op_tag="memref.alloc")
            b.emit(
                f"memref.copy {rc}, {ub} : {gm_view_ty} to {ub_ty}",
                indent=3,
                op_tag="memref.copy",
            )
            b.emit(
                f"{t_in} = bufferization.to_tensor {ub} restrict writable : {ub_ty}",
                indent=3,
                op_tag="bufferization.to_tensor",
            )
            loaded.append(t_in)

        final_t = self._emit_tensor_chain(
            b, rng, loaded, shape, dtype, indent=3, profile="ttadapter"
        )
        rc_out = b.fresh("rc_out")
        b.emit(
            f"{rc_out} = memref.reinterpret_cast %out0 to offset: [{idx_off}], "
            f"sizes: [{tile}], strides: [1] : {gm_dyn_ty} to {gm_view_ty}",
            indent=3,
            op_tag="memref.reinterpret_cast",
        )
        b.emit(
            f"bufferization.materialize_in_destination {final_t} "
            f"in writable {rc_out} : ({tensor_ty}, {gm_view_ty}) -> ()",
            indent=3,
            op_tag="bufferization.materialize_in_destination",
        )
        b.emit("}", indent=2)
        b.emit("return", indent=2, op_tag="func.return")
        b.emit("}", indent=1)
        b.emit("}", indent=0)

        return GeneratedProgram(
            mlir_text="\n".join(b.lines) + "\n",
            profile="ttadapter",
            topology="tiled_scf_for",
            seed=seed,
            dtype=dtype,
            shape=shape,
            op_counts=b.op_counts,
            recommended_flags=[
                "--enable-hfusion-compile=true",
                "--enable-hivm-compile=true",
                "--enable-triton-kernel-compile=true",
            ],
        )

    def _generate_ttadapter_cube_vector_mix(
        self, rng: random.Random, seed: int
    ) -> GeneratedProgram:
        """Generate a mixed Cube+Vector (linalg.matmul + vector chain) ttadapter kernel."""
        b = _SSABuilder()
        in_dtype = self._pick_dtype(rng, ("f16", "f32", "bf16"))
        m_dim, k_dim, n_dim = rng.choice(
            [(16, 16, 16), (32, 32, 32), (32, 64, 32), (64, 32, 64), (64, 64, 64)]
        )
        lhs_shape = (m_dim, k_dim)
        rhs_shape = (k_dim, n_dim)
        out_shape = (m_dim, n_dim)

        lhs_strides = self._row_major_strides(lhs_shape)
        rhs_strides = self._row_major_strides(rhs_shape)
        out_strides = self._row_major_strides(out_shape)

        gm_in_ty = format_memref_type((None,), in_dtype)
        gm_out_ty = format_memref_type((None,), "f32")
        lhs_view_ty = format_memref_type(lhs_shape, in_dtype, strided=(lhs_strides, None))
        rhs_view_ty = format_memref_type(rhs_shape, in_dtype, strided=(rhs_strides, None))
        out_view_ty = format_memref_type(out_shape, "f32", strided=(out_strides, None))
        lhs_ub_ty = format_memref_type(lhs_shape, in_dtype)
        rhs_ub_ty = format_memref_type(rhs_shape, in_dtype)
        lhs_tensor_ty = format_tensor_type(lhs_shape, in_dtype)
        rhs_tensor_ty = format_tensor_type(rhs_shape, in_dtype)
        acc_tensor_ty = format_tensor_type(out_shape, "f32")

        b.emit("module {", indent=0)
        b.emit(
            f"func.func @ttadapter_cv_mix_{seed}("
            "%lock: memref<?xi8>, %workspace: memref<?xi8>, "
            f"%lhs_gm: {gm_in_ty} {{tt.divisibility = 16 : i32}}, "
            f"%rhs_gm: {gm_in_ty} {{tt.divisibility = 16 : i32}}, "
            f"%bias_gm: {gm_out_ty} {{tt.divisibility = 16 : i32}}, "
            f"%out_gm: {gm_out_ty} {{tt.divisibility = 16 : i32}}, "
            "%gx: i32, %gy: i32, %gz: i32, %pid_x: i32, %pid_y: i32, %pid_z: i32) "
            'attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, '
            'global_kernel = "local", mix_mode = "mix"} {',
            indent=1,
        )

        c_lhs = b.fresh("c_lhs")
        c_rhs = b.fresh("c_rhs")
        c_out = b.fresh("c_out")
        off_lhs_i32 = b.fresh("off_l")
        off_rhs_i32 = b.fresh("off_r")
        off_out_i32 = b.fresh("off_o")
        off_lhs = b.fresh("idx_l")
        off_rhs = b.fresh("idx_r")
        off_out = b.fresh("idx_o")

        b.emit(
            f"{c_lhs} = arith.constant {m_dim * k_dim} : i32",
            indent=2,
            op_tag="arith.constant",
        )
        b.emit(
            f"{c_rhs} = arith.constant {k_dim * n_dim} : i32",
            indent=2,
            op_tag="arith.constant",
        )
        b.emit(
            f"{c_out} = arith.constant {m_dim * n_dim} : i32",
            indent=2,
            op_tag="arith.constant",
        )
        b.emit(f"{off_lhs_i32} = arith.muli %pid_x, {c_lhs} : i32", 2, "arith.muli")
        b.emit(f"{off_rhs_i32} = arith.muli %pid_x, {c_rhs} : i32", 2, "arith.muli")
        b.emit(f"{off_out_i32} = arith.muli %pid_x, {c_out} : i32", 2, "arith.muli")
        b.emit(f"{off_lhs} = arith.index_cast {off_lhs_i32} : i32 to index", 2, "arith.index_cast")
        b.emit(f"{off_rhs} = arith.index_cast {off_rhs_i32} : i32 to index", 2, "arith.index_cast")
        b.emit(f"{off_out} = arith.index_cast {off_out_i32} : i32 to index", 2, "arith.index_cast")

        # Load LHS, RHS, and Vector bias tile
        rc_l = b.fresh("rc_l")
        ub_l = b.fresh("ub_l")
        t_l = b.fresh("t_l")
        b.emit(
            f"{rc_l} = memref.reinterpret_cast %lhs_gm to offset: [{off_lhs}], "
            f"sizes: [{m_dim}, {k_dim}], strides: [{lhs_strides[0]}, {lhs_strides[1]}] : "
            f"{gm_in_ty} to {lhs_view_ty}",
            2,
            "memref.reinterpret_cast",
        )
        b.emit(f"{ub_l} = memref.alloc() : {lhs_ub_ty}", 2, "memref.alloc")
        b.emit(f"memref.copy {rc_l}, {ub_l} : {lhs_view_ty} to {lhs_ub_ty}", 2, "memref.copy")
        b.emit(
            f"{t_l} = bufferization.to_tensor {ub_l} restrict writable : {lhs_ub_ty}",
            2,
            "bufferization.to_tensor",
        )

        rc_r = b.fresh("rc_r")
        ub_r = b.fresh("ub_r")
        t_r = b.fresh("t_r")
        b.emit(
            f"{rc_r} = memref.reinterpret_cast %rhs_gm to offset: [{off_rhs}], "
            f"sizes: [{k_dim}, {n_dim}], strides: [{rhs_strides[0]}, {rhs_strides[1]}] : "
            f"{gm_in_ty} to {rhs_view_ty}",
            2,
            "memref.reinterpret_cast",
        )
        b.emit(f"{ub_r} = memref.alloc() : {rhs_ub_ty}", 2, "memref.alloc")
        b.emit(f"memref.copy {rc_r}, {ub_r} : {rhs_view_ty} to {rhs_ub_ty}", 2, "memref.copy")
        b.emit(
            f"{t_r} = bufferization.to_tensor {ub_r} restrict writable : {rhs_ub_ty}",
            2,
            "bufferization.to_tensor",
        )

        bias_ub_ty = format_memref_type(out_shape, "f32")
        rc_b = b.fresh("rc_b")
        ub_b = b.fresh("ub_b")
        t_b = b.fresh("t_b")
        b.emit(
            f"{rc_b} = memref.reinterpret_cast %bias_gm to offset: [{off_out}], "
            f"sizes: [{m_dim}, {n_dim}], strides: [{out_strides[0]}, {out_strides[1]}] : "
            f"{gm_out_ty} to {out_view_ty}",
            2,
            "memref.reinterpret_cast",
        )
        b.emit(f"{ub_b} = memref.alloc() : {bias_ub_ty}", 2, "memref.alloc")
        b.emit(f"memref.copy {rc_b}, {ub_b} : {out_view_ty} to {bias_ub_ty}", 2, "memref.copy")
        b.emit(
            f"{t_b} = bufferization.to_tensor {ub_b} restrict writable : {bias_ub_ty}",
            2,
            "bufferization.to_tensor",
        )

        zero_f32 = b.fresh("zero")
        acc_empty = b.fresh("acc_empty")
        acc_init = b.fresh("acc_init")
        mm = b.fresh("mm")
        b.emit(f"{zero_f32} = arith.constant 0.000000e+00 : f32", 2, "arith.constant")
        b.emit(f"{acc_empty} = tensor.empty() : {acc_tensor_ty}", 2, "tensor.empty")
        b.emit(
            f"{acc_init} = linalg.fill ins({zero_f32} : f32) "
            f"outs({acc_empty} : {acc_tensor_ty}) -> {acc_tensor_ty}",
            2,
            "linalg.fill",
        )
        b.emit(
            f"{mm} = linalg.matmul ins({t_l}, {t_r} : {lhs_tensor_ty}, {rhs_tensor_ty}) "
            f"outs({acc_init} : {acc_tensor_ty}) -> {acc_tensor_ty}",
            2,
            "linalg.matmul",
        )

        # Follow Cube matmul with a Vector operation chain over (mm, t_b).
        post_len = max(2, rng.randint(self.config.min_chain_len, self.config.max_chain_len) // 2)
        final_vec = self._emit_tensor_chain(
            b,
            rng,
            [mm, t_b],
            out_shape,
            "f32",
            indent=2,
            profile="ttadapter",
            chain_len=post_len,
        )

        rc_out = b.fresh("rc_out")
        b.emit(
            f"{rc_out} = memref.reinterpret_cast %out_gm to offset: [{off_out}], "
            f"sizes: [{m_dim}, {n_dim}], strides: [{out_strides[0]}, {out_strides[1]}] : "
            f"{gm_out_ty} to {out_view_ty}",
            2,
            "memref.reinterpret_cast",
        )
        b.emit(
            f"bufferization.materialize_in_destination {final_vec} "
            f"in writable {rc_out} : ({acc_tensor_ty}, {out_view_ty}) -> ()",
            2,
            "bufferization.materialize_in_destination",
        )
        b.emit("return", indent=2, op_tag="func.return")
        b.emit("}", indent=1)
        b.emit("}", indent=0)

        return GeneratedProgram(
            mlir_text="\n".join(b.lines) + "\n",
            profile="ttadapter",
            topology="cube_vector_mix",
            seed=seed,
            dtype=in_dtype,
            shape=out_shape,
            op_counts=b.op_counts,
            recommended_flags=[
                "--enable-hfusion-compile=true",
                "--enable-hivm-compile=true",
                "--enable-triton-kernel-compile=true",
            ],
        )

    def _generate_hfusion(self, rng: random.Random, seed: int) -> GeneratedProgram:
        """Generate a direct HFusion device kernel (hfusion/linalg/scf/tensor)."""
        b = _SSABuilder()
        dtype = self._pick_dtype(rng, ("f32", "f16", "i32", "i16"))
        shape = self._pick_shape_1d_or_2d(rng, force_1d=False)
        tensor_ty = format_tensor_type(shape, dtype)
        num_inputs = rng.choice([2, 3])
        arg_list = [f"%arg{i}: {tensor_ty}" for i in range(num_inputs)]

        b.emit("module {", indent=0)
        b.emit(
            f"func.func @hfusion_stress_{seed}({', '.join(arg_list)}) -> {tensor_ty} "
            "attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {",
            indent=1,
        )
        inputs = [f"%arg{i}" for i in range(num_inputs)]
        res = self._emit_tensor_chain(
            b, rng, inputs, shape, dtype, indent=2, profile="hfusion"
        )
        b.emit(f"return {res} : {tensor_ty}", indent=2, op_tag="func.return")
        b.emit("}", indent=1)
        b.emit("}", indent=0)

        return GeneratedProgram(
            mlir_text="\n".join(b.lines) + "\n",
            profile="hfusion",
            topology="hfusion_tensor_dag",
            seed=seed,
            dtype=dtype,
            shape=shape,
            op_counts=b.op_counts,
            recommended_flags=[
                "--enable-hfusion-compile=true",
                "--enable-hivm-compile=true",
            ],
        )

    def _generate_hivm(self, rng: random.Random, seed: int) -> GeneratedProgram:
        """Generate a direct HIVM HIR kernel over GM/UB memrefs and scf."""
        b = _SSABuilder()
        dtype = self._pick_dtype(rng, ("f16", "f32", "i32", "i16"))
        shape = rng.choice(ALIGNED_1D_SHAPES[:6] + ALIGNED_2D_SHAPES[:4])
        gm_ty = format_memref_type(shape, dtype, address_space="gm")
        ub_ty = format_memref_type(shape, dtype, address_space="ub")
        num_inputs = rng.choice([2, 3])

        arg_defs = [f"%gm_in{i}: {gm_ty}" for i in range(num_inputs)]
        arg_defs.append(f"%gm_out: {gm_ty}")

        b.emit("module {", indent=0)
        b.emit(
            f"func.func @hivm_stress_{seed}({', '.join(arg_defs)}) "
            "attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, "
            "hivm.func_core_type = #hivm.func_core_type<AIV>} {",
            indent=1,
        )

        ub_pool: List[str] = []
        for i in range(num_inputs):
            ub_in = b.fresh("ub_in")
            b.emit(
                f"{ub_in} = memref.alloc() : {ub_ty}", indent=2, op_tag="memref.alloc"
            )
            b.emit(
                f"hivm.hir.load ins(%gm_in{i} : {gm_ty}) outs({ub_in} : {ub_ty})",
                indent=2,
                op_tag="hivm.hir.load",
            )
            ub_pool.append(ub_in)

        steps = rng.randint(self.config.min_chain_len, self.config.max_chain_len)
        use_loop = self.config.allow_control_flow and rng.random() < 0.35
        indent = 2
        if use_loop:
            c0 = b.fresh("c0")
            c2 = b.fresh("c2")
            c1 = b.fresh("c1")
            iv = b.fresh("iv")
            b.emit(f"{c0} = arith.constant 0 : index", 2, "arith.constant")
            b.emit(f"{c2} = arith.constant 2 : index", 2, "arith.constant")
            b.emit(f"{c1} = arith.constant 1 : index", 2, "arith.constant")
            b.emit(f"scf.for {iv} = {c0} to {c2} step {c1} {{", 2, "scf.for")
            indent = 3

        for _ in range(steps):
            spec = self._sample_spec(
                rng, profile="hivm", dtype=dtype, rank=len(shape), depth=1
            )
            dst = b.fresh("ub_tmp")
            b.emit(
                f"{dst} = memref.alloc() : {ub_ty}",
                indent=indent,
                op_tag="memref.alloc",
            )
            if spec.arity == 1:
                src = ub_pool[-1] if rng.random() < 0.7 else rng.choice(ub_pool)
                if spec.op_name in {"hivm.hir.vsqrt", "hivm.hir.vrec"}:
                    abs_buf = b.fresh("ub_abs")
                    b.emit(
                        f"{abs_buf} = memref.alloc() : {ub_ty}",
                        indent=indent,
                        op_tag="memref.alloc",
                    )
                    b.emit(
                        f"hivm.hir.vabs ins({src} : {ub_ty}) outs({abs_buf} : {ub_ty})",
                        indent=indent,
                        op_tag="hivm.hir.vabs",
                    )
                    src = abs_buf
                b.emit(
                    f"{spec.op_name} ins({src} : {ub_ty}) outs({dst} : {ub_ty})",
                    indent=indent,
                    op_tag=spec.op_name,
                )
            else:
                lhs = ub_pool[-1]
                rhs = rng.choice(ub_pool[:-1]) if len(ub_pool) > 1 else ub_pool[0]
                b.emit(
                    f"{spec.op_name} ins({lhs}, {rhs} : {ub_ty}, {ub_ty}) "
                    f"outs({dst} : {ub_ty})",
                    indent=indent,
                    op_tag=spec.op_name,
                )
            ub_pool.append(dst)

        b.emit(
            f"hivm.hir.store ins({ub_pool[-1]} : {ub_ty}) outs(%gm_out : {gm_ty})",
            indent=indent,
            op_tag="hivm.hir.store",
        )
        if use_loop:
            b.emit("}", indent=2)

        b.emit("return", indent=2, op_tag="func.return")
        b.emit("}", indent=1)
        b.emit("}", indent=0)

        return GeneratedProgram(
            mlir_text="\n".join(b.lines) + "\n",
            profile="hivm",
            topology="hivm_ub_chain",
            seed=seed,
            dtype=dtype,
            shape=shape,
            op_counts=b.op_counts,
            recommended_flags=[
                "--enable-hivm-compile=true",
                "--enable-hfusion-compile=false",
            ],
        )
