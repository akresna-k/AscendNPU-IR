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

"""SynthFuzz-inspired context-aware MLIR corpus mutator for bishengir-compile.

Mines real `.mlir` test cases (such as `bishengir/test/bishengir-compile/triton`,
`hfusion`, and `hivm`), identifies typed SSA definitions and their lexical scopes,
and applies parameterized, type-preserving mutations:
  1. `splice_tensor_chain`: inserts a multi-op HFusion/Linalg/Arith/Math chain
     after a matched `tensor<SHAPExDTYPE>` producer and rewires downstream uses.
  2. `wrap_scf_if_branch`: wraps a live `tensor<SHAPExDTYPE>` value in a
     value-yielding `scf.if` diamond with distinct operations per branch.
  3. `wrap_scf_for_accum`: wraps a live `tensor<SHAPExDTYPE>` value in a bounded
     `scf.for ... iter_args(...)` accumulation loop.
  4. `substitute_peer_op`: replaces elementwise ops / `#hfusion.unary_fn` /
     `#hfusion.binary_fn` / `#linalg.binary_fn` with type-compatible peers.
  5. `splice_hivm_ub_chain`: inserts `memref.alloc` + `hivm.hir.v*` chains on
     matched `memref<..., #hivm.address_space<ub>>` values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import random
import re
import shlex
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from .ods_specs import (
        HFUSION_FLOAT_BINARY_FNS,
        HFUSION_FLOAT_UNARY_FNS,
        HFUSION_INT_BINARY_FNS,
        HFUSION_INT_UNARY_FNS,
        LINALG_BINARY_FNS,
        is_float_dtype,
        is_int_dtype,
    )
except ImportError:
    from ods_specs import (  # type: ignore[no-redef]
        HFUSION_FLOAT_BINARY_FNS,
        HFUSION_FLOAT_UNARY_FNS,
        HFUSION_INT_BINARY_FNS,
        HFUSION_INT_UNARY_FNS,
        LINALG_BINARY_FNS,
        is_float_dtype,
        is_int_dtype,
    )


_TENSOR_SSA_DEF_RE = re.compile(
    r"^(?P<indent>\s*)(?P<ssa>%[A-Za-z0-9_.$]+)\s*=\s*(?P<op>[A-Za-z0-9_.]+\.[A-Za-z0-9_.]+)\b"
    r"(?P<body_no_brace>[^{}]*?)(?:->\s*|\:\s*)"
    r"(?P<type>tensor<(?P<dims>(?:\d+x)+)(?P<dtype>f16|f32|bf16|i8|i16|i32)>)"
    r"(?:\s+loc\([^)]*\))?\s*$"
)

_BUFFER_TO_TENSOR_RE = re.compile(
    r"^(?P<indent>\s*)(?P<ssa>%[A-Za-z0-9_.$]+)\s*=\s*bufferization\.to_tensor\b"
    r"[^{}]*?:\s*memref<(?P<dims>(?:\d+x)+)(?P<dtype>f16|f32|bf16|i8|i16|i32)>\s*"
    r"(?:loc\([^)]*\))?\s*$"
)

_HIVM_UB_ALLOC_RE = re.compile(
    r"^(?P<indent>\s*)(?P<ssa>%[A-Za-z0-9_.$]+)\s*=\s*memref\.alloc\(\)\s*:\s*"
    r"(?P<type>memref<(?P<dims>(?:\d+x)+)(?P<dtype>f16|f32|bf16|i8|i16|i32),\s*"
    r"#hivm\.address_space<ub>>)\s*$"
)

_RUN_LINE_RE = re.compile(r"^\s*//\s*RUN:\s*(.*)$")

_FLOAT_BIN_PEERS: Tuple[str, ...] = (
    "arith.addf",
    "arith.subf",
    "arith.mulf",
    "arith.maxnumf",
    "arith.minnumf",
)
_INT_BIN_PEERS: Tuple[str, ...] = (
    "arith.addi",
    "arith.subi",
    "arith.muli",
    "arith.andi",
    "arith.ori",
    "arith.xori",
    "arith.maxsi",
    "arith.minsi",
)
_MATH_UNARY_PEERS: Tuple[str, ...] = (
    "math.exp",
    "math.exp2",
    "math.absf",
    "math.tanh",
)


@dataclass
class SeedCase:
    """A seed MLIR file discovered from a test corpus."""

    path: Path
    mlir_text: str
    inferred_flags: List[str] = field(default_factory=list)


@dataclass
class MutatedProgram:
    """Result of applying one or more SynthFuzz-style mutations to a seed."""

    mlir_text: str
    seed_path: Optional[Path]
    seed: int
    applied_mutations: List[str]
    inferred_flags: List[str] = field(default_factory=list)


@dataclass
class _TensorDefSite:
    line_idx: int
    indent: str
    ssa_name: str
    tensor_type: str
    dtype: str


def extract_run_flags_from_seed(text: str) -> List[str]:
    """Extract bishengir-compile CLI options from a lit `// RUN:` header."""
    lines = text.splitlines()
    joined_runs: List[str] = []
    current = ""
    for line in lines:
        m = _RUN_LINE_RE.match(line)
        if not m:
            if current:
                joined_runs.append(current)
                current = ""
            continue
        frag = m.group(1).strip()
        if frag.endswith("\\"):
            current = f"{current} {frag[:-1].strip()}".strip()
        else:
            current = f"{current} {frag}".strip()
            joined_runs.append(current)
            current = ""
    if current:
        joined_runs.append(current)

    for cmd in joined_runs:
        if "not " in cmd or "--help" in cmd or "--version" in cmd:
            continue
        if "bishengir-compile" not in cmd:
            continue
        # Strip pipes / redirects after bishengir-compile invocation.
        cmd_main = re.split(r"[|;>]", cmd)[0]
        try:
            tokens = shlex.split(cmd_main)
        except ValueError:
            tokens = cmd_main.split()
        try:
            bc_idx = next(
                i for i, tok in enumerate(tokens) if tok.endswith("bishengir-compile")
            )
        except StopIteration:
            continue
        extracted: List[str] = []
        skip_next = False
        for i, tok in enumerate(tokens[bc_idx + 1 :]):
            if skip_next:
                skip_next = False
                continue
            if tok in {"-o", "--save-temps"}:
                skip_next = True
                continue
            if (
                tok.startswith("%")
                or tok.startswith("2>")
                or tok.startswith("--save-temps=")
                or tok.startswith("--mlir-print-ir")
                or tok.startswith("--debug-only")
                or tok.startswith("--enable-cpu-runner")
            ):
                continue
            if tok.startswith("-"):
                extracted.append(tok)
        return extracted
    return []


def load_seed_corpus(
    corpus_dirs: Sequence[Path],
    include_triton_only: bool = False,
) -> List[SeedCase]:
    """Load positive, single-module `.mlir` seeds for bishengir-compile."""
    seeds: List[SeedCase] = []
    for base_dir in corpus_dirs:
        if base_dir.is_file() and base_dir.suffix == ".mlir":
            candidates = [base_dir]
        elif base_dir.is_dir():
            candidates = sorted(base_dir.rglob("*.mlir"))
        else:
            continue

        for path in candidates:
            if include_triton_only and "triton" not in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            # Skip multi-file split-file tests, negative crash tests, or raw tt.func SIMT tests
            # unless flags explicitly configure them.
            if "split-file " in text or "// -----" in text:
                continue
            if "RUN: not " in text:
                continue
            if "func.func " not in text:
                continue
            flags = extract_run_flags_from_seed(text)
            # Strip FileCheck/RUN comments only if needed? Keeping comments is valid MLIR,
            # and helps preserve provenance.
            seeds.append(SeedCase(path=path, mlir_text=text, inferred_flags=flags))
    return seeds


class MLIRCorpusMutator:
    """Parameterized context-dependent MLIR mutator inspired by SynthFuzz."""

    def __init__(self, max_mutations_per_case: int = 3) -> None:
        self.max_mutations_per_case = max(1, max_mutations_per_case)

    def mutate(
        self,
        seed_case: SeedCase,
        seed: int,
        num_mutations: Optional[int] = None,
    ) -> MutatedProgram:
        """Apply `num_mutations` type-preserving edits to `seed_case`."""
        rng = random.Random(seed)
        text = seed_case.mlir_text
        count = num_mutations or rng.randint(1, self.max_mutations_per_case)
        applied: List[str] = []

        operators = [
            ("splice_tensor_chain", self._mutate_splice_tensor_chain),
            ("substitute_peer_op", self._mutate_substitute_peer_op),
            ("wrap_scf_if_branch", self._mutate_wrap_scf_if),
            ("wrap_scf_for_accum", self._mutate_wrap_scf_for),
            ("splice_hivm_ub_chain", self._mutate_splice_hivm_ub_chain),
        ]

        for step in range(count):
            shuffled = list(operators)
            rng.shuffle(shuffled)
            for name, fn in shuffled:
                new_text = fn(text, rng, tag=f"m{seed}_{step}")
                if new_text is not None and new_text != text:
                    text = new_text
                    applied.append(name)
                    break

        return MutatedProgram(
            mlir_text=text,
            seed_path=seed_case.path,
            seed=seed,
            applied_mutations=applied,
            inferred_flags=list(seed_case.inferred_flags),
        )

    @staticmethod
    def _find_tensor_defs(lines: Sequence[str]) -> List[_TensorDefSite]:
        sites: List[_TensorDefSite] = []
        for idx, line in enumerate(lines):
            m = _TENSOR_SSA_DEF_RE.match(line)
            if m:
                if m.group("op") in ("arith.cmpi", "arith.cmpf"):
                    continue
                dtype = m.group("dtype")
                sites.append(
                    _TensorDefSite(
                        line_idx=idx,
                        indent=m.group("indent"),
                        ssa_name=m.group("ssa"),
                        tensor_type=m.group("type"),
                        dtype=dtype,
                    )
                )
                continue
            mb = _BUFFER_TO_TENSOR_RE.match(line)
            if mb:
                dims = mb.group("dims")
                dtype = mb.group("dtype")
                sites.append(
                    _TensorDefSite(
                        line_idx=idx,
                        indent=mb.group("indent"),
                        ssa_name=mb.group("ssa"),
                        tensor_type=f"tensor<{dims}{dtype}>",
                        dtype=dtype,
                    )
                )
        return sites

    @staticmethod
    def _replace_downstream_uses(
        lines: List[str], start_line: int, old_ssa: str, new_ssa: str
    ) -> int:
        """Replace downstream SSA token occurrences of `old_ssa` within the same function."""
        pattern = re.compile(rf"(?<![A-Za-z0-9_.$]){re.escape(old_ssa)}(?![A-Za-z0-9_.$])")
        replaced = 0
        for idx in range(start_line, len(lines)):
            stripped = lines[idx].strip()
            if stripped.startswith("func.func "):
                break
            new_line, n_sub = pattern.subn(new_ssa, lines[idx])
            if n_sub > 0:
                lines[idx] = new_line
                replaced += n_sub
        return replaced

    def _emit_mini_chain(
        self,
        rng: random.Random,
        src_ssa: str,
        tensor_type: str,
        dtype: str,
        indent: str,
        tag: str,
        chain_len: int = 2,
    ) -> Tuple[List[str], str]:
        """Synthesize a self-contained type-preserving op snippet starting from `src_ssa`."""
        emitted: List[str] = []
        cur = src_ssa
        prev = src_ssa
        for k in range(chain_len):
            uid = f"{tag}_{k}"
            if is_float_dtype(dtype):
                choice = rng.choice(["arith_bin", "math_unary", "hfusion_unary", "hfusion_bin"])
                if choice == "arith_bin":
                    op = rng.choice(_FLOAT_BIN_PEERS)
                    nxt = f"%mut_{uid}"
                    emitted.append(f"{indent}{nxt} = {op} {cur}, {prev} : {tensor_type}")
                elif choice == "math_unary" and dtype in ("f16", "f32"):
                    op = rng.choice(("math.absf", "math.tanh", "math.exp2"))
                    nxt = f"%mut_{uid}"
                    emitted.append(f"{indent}{nxt} = {op} {cur} : {tensor_type}")
                elif choice == "hfusion_unary" and dtype in ("f16", "f32"):
                    fn = rng.choice(("relu", "tanh", "cos", "sin", "erf", "abs"))
                    if fn == "abs":
                        nxt = f"%mut_{uid}"
                        emitted.append(f"{indent}{nxt} = math.absf {cur} : {tensor_type}")
                    else:
                        emp = f"%mut_emp_{uid}"
                        nxt = f"%mut_{uid}"
                        emitted.append(f"{indent}{emp} = tensor.empty() : {tensor_type}")
                        emitted.append(
                            f"{indent}{nxt} = hfusion.elemwise_unary "
                            f"{{fun = #hfusion.unary_fn<{fn}>}} "
                            f"ins({cur} : {tensor_type}) outs({emp} : {tensor_type}) -> {tensor_type}"
                        )
                elif choice == "hfusion_bin" and dtype in ("f16", "f32"):
                    fn = rng.choice(("minf", "maxf", "minnumf", "maxnumf"))
                    emp = f"%mut_emp_{uid}"
                    nxt = f"%mut_{uid}"
                    emitted.append(f"{indent}{emp} = tensor.empty() : {tensor_type}")
                    emitted.append(
                        f"{indent}{nxt} = hfusion.elemwise_binary "
                        f"{{fun = #hfusion.binary_fn<{fn}>}} "
                        f"ins({cur}, {prev} : {tensor_type}, {tensor_type}) "
                        f"outs({emp} : {tensor_type}) -> {tensor_type}"
                    )
                else:
                    op = rng.choice(_FLOAT_BIN_PEERS)
                    nxt = f"%mut_{uid}"
                    emitted.append(f"{indent}{nxt} = {op} {cur}, {prev} : {tensor_type}")
            elif is_int_dtype(dtype):
                if rng.random() < 0.55 or dtype == "i8":
                    peers = [p for p in _INT_BIN_PEERS if not (dtype == "i8" and p == "arith.muli")]
                    op = rng.choice(peers)
                    nxt = f"%mut_{uid}"
                    emitted.append(f"{indent}{nxt} = {op} {cur}, {prev} : {tensor_type}")
                else:
                    fn = rng.choice(HFUSION_INT_BINARY_FNS)
                    emp = f"%mut_emp_{uid}"
                    nxt = f"%mut_{uid}"
                    emitted.append(f"{indent}{emp} = tensor.empty() : {tensor_type}")
                    emitted.append(
                        f"{indent}{nxt} = hfusion.elemwise_binary "
                        f"{{fun = #hfusion.binary_fn<{fn}>}} "
                        f"ins({cur}, {prev} : {tensor_type}, {tensor_type}) "
                        f"outs({emp} : {tensor_type}) -> {tensor_type}"
                    )
            else:
                return [], src_ssa
            prev = cur
            cur = nxt
        return emitted, cur

    def _mutate_splice_tensor_chain(
        self, text: str, rng: random.Random, tag: str
    ) -> Optional[str]:
        lines = text.splitlines()
        sites = self._find_tensor_defs(lines)
        if not sites:
            return None
        site = rng.choice(sites)
        chain_lines, final_ssa = self._emit_mini_chain(
            rng,
            src_ssa=site.ssa_name,
            tensor_type=site.tensor_type,
            dtype=site.dtype,
            indent=site.indent,
            tag=tag,
            chain_len=rng.randint(2, 4),
        )
        if not chain_lines:
            return None
        replaced = self._replace_downstream_uses(
            lines, site.line_idx + 1, site.ssa_name, final_ssa
        )
        if replaced == 0:
            return None
        updated = (
            lines[: site.line_idx + 1] + chain_lines + lines[site.line_idx + 1 :]
        )
        return "\n".join(updated) + "\n"

    def _mutate_wrap_scf_if(
        self, text: str, rng: random.Random, tag: str
    ) -> Optional[str]:
        lines = text.splitlines()
        sites = self._find_tensor_defs(lines)
        if not sites:
            return None
        site = rng.choice(sites)
        ind = site.indent
        inner_ind = ind + "  "

        then_lines, then_ssa = self._emit_mini_chain(
            rng, site.ssa_name, site.tensor_type, site.dtype, inner_ind, f"{tag}_t", 1
        )
        else_lines, else_ssa = self._emit_mini_chain(
            rng, site.ssa_name, site.tensor_type, site.dtype, inner_ind, f"{tag}_e", 1
        )
        if not then_lines or not else_lines:
            return None

        c_a = f"%mut_ca_{tag}"
        c_b = f"%mut_cb_{tag}"
        cond = f"%mut_cond_{tag}"
        if_out = f"%mut_if_{tag}"
        block = [
            f"{ind}{c_a} = arith.constant {rng.randint(1, 5)} : i32",
            f"{ind}{c_b} = arith.constant {rng.randint(1, 5)} : i32",
            f"{ind}{cond} = arith.cmpi sle, {c_a}, {c_b} : i32",
            f"{ind}{if_out} = scf.if {cond} -> ({site.tensor_type}) {{",
            *then_lines,
            f"{inner_ind}scf.yield {then_ssa} : {site.tensor_type}",
            f"{ind}}} else {{",
            *else_lines,
            f"{inner_ind}scf.yield {else_ssa} : {site.tensor_type}",
            f"{ind}}}",
        ]
        replaced = self._replace_downstream_uses(
            lines, site.line_idx + 1, site.ssa_name, if_out
        )
        if replaced == 0:
            return None
        updated = lines[: site.line_idx + 1] + block + lines[site.line_idx + 1 :]
        return "\n".join(updated) + "\n"

    def _mutate_wrap_scf_for(
        self, text: str, rng: random.Random, tag: str
    ) -> Optional[str]:
        lines = text.splitlines()
        sites = [
            s for s in self._find_tensor_defs(lines) if s.dtype in ("f16", "f32", "i32")
        ]
        if not sites:
            return None
        site = rng.choice(sites)
        ind = site.indent
        inner_ind = ind + "  "
        acc_arg = f"%mut_acc_{tag}"
        body_lines, body_ssa = self._emit_mini_chain(
            rng, acc_arg, site.tensor_type, site.dtype, inner_ind, f"{tag}_f", 1
        )
        if not body_lines:
            return None

        lb = f"%mut_lb_{tag}"
        ub = f"%mut_ub_{tag}"
        st = f"%mut_st_{tag}"
        iv = f"%mut_iv_{tag}"
        for_out = f"%mut_for_{tag}"
        trips = rng.choice([2, 3])
        block = [
            f"{ind}{lb} = arith.constant 0 : i32",
            f"{ind}{ub} = arith.constant {trips} : i32",
            f"{ind}{st} = arith.constant 1 : i32",
            f"{ind}{for_out} = scf.for {iv} = {lb} to {ub} step {st} "
            f"iter_args({acc_arg} = {site.ssa_name}) -> ({site.tensor_type}) : i32 {{",
            *body_lines,
            f"{inner_ind}scf.yield {body_ssa} : {site.tensor_type}",
            f"{ind}}}",
        ]
        replaced = self._replace_downstream_uses(
            lines, site.line_idx + 1, site.ssa_name, for_out
        )
        if replaced == 0:
            return None
        updated = lines[: site.line_idx + 1] + block + lines[site.line_idx + 1 :]
        return "\n".join(updated) + "\n"

    def _mutate_substitute_peer_op(
        self, text: str, rng: random.Random, tag: str
    ) -> Optional[str]:
        del tag
        lines = text.splitlines()
        candidates: List[Tuple[int, str]] = []

        for idx, line in enumerate(lines):
            if line.lstrip().startswith("//"):
                continue
            for peer in _FLOAT_BIN_PEERS:
                if f"= {peer} " in line and ": tensor<" in line:
                    alts = [p for p in _FLOAT_BIN_PEERS if p != peer]
                    candidates.append(
                        (idx, line.replace(f"= {peer} ", f"= {rng.choice(alts)} ", 1))
                    )
            for peer in _INT_BIN_PEERS:
                if f"= {peer} " in line and ": tensor<" in line:
                    alts = [p for p in _INT_BIN_PEERS if p != peer and "i8" not in line]
                    if alts:
                        candidates.append(
                            (idx, line.replace(f"= {peer} ", f"= {rng.choice(alts)} ", 1))
                        )
            for peer in _MATH_UNARY_PEERS:
                if f"= {peer} " in line and ": tensor<" in line:
                    alts = [p for p in _MATH_UNARY_PEERS if p != peer]
                    candidates.append(
                        (idx, line.replace(f"= {peer} ", f"= {rng.choice(alts)} ", 1))
                    )
            m_hfu = re.search(r"#hfusion\.unary_fn<([a-zA-Z0-9_]+)>", line)
            if m_hfu and m_hfu.group(1) in HFUSION_FLOAT_UNARY_FNS:
                cur_fn = m_hfu.group(1)
                safe_fns = ("relu", "tanh", "sin", "cos", "atan", "erf", "exp2")
                alts = [f for f in safe_fns if f != cur_fn]
                if alts:
                    candidates.append(
                        (
                            idx,
                            line.replace(
                                f"#hfusion.unary_fn<{cur_fn}>",
                                f"#hfusion.unary_fn<{rng.choice(alts)}>",
                                1,
                            ),
                        )
                    )
            m_lnb = re.search(r"#linalg\.binary_fn<([a-zA-Z0-9_]+)>", line)
            if m_lnb and m_lnb.group(1) in LINALG_BINARY_FNS:
                cur_fn = m_lnb.group(1)
                alts = [f for f in LINALG_BINARY_FNS if f != cur_fn]
                if alts:
                    candidates.append(
                        (
                            idx,
                            line.replace(
                                f"#linalg.binary_fn<{cur_fn}>",
                                f"#linalg.binary_fn<{rng.choice(alts)}>",
                                1,
                            ),
                        )
                    )

        if not candidates:
            return None
        chosen_idx, replacement = rng.choice(candidates)
        lines[chosen_idx] = replacement
        return "\n".join(lines) + "\n"

    def _mutate_splice_hivm_ub_chain(
        self, text: str, rng: random.Random, tag: str
    ) -> Optional[str]:
        """Insert a `hivm.hir.v*` UB operation after an initial UB fill/load/vadd."""
        lines = text.splitlines()
        alloc_types: Dict[str, Tuple[str, str]] = {}
        for line in lines:
            m = _HIVM_UB_ALLOC_RE.match(line)
            if m:
                alloc_types[m.group("ssa")] = (m.group("type"), m.group("dtype"))

        if not alloc_types:
            return None

        insert_sites: List[Tuple[int, str, str, str, str]] = []
        out_re = re.compile(
            r"^(?P<indent>\s*)hivm\.hir\.(?:load|vadd|vsub|vmul|vexp|vabs|vrelu)\b"
            r".*outs\((?P<dst>%[A-Za-z0-9_.$]+)\s*:"
        )
        for idx, line in enumerate(lines):
            mo = out_re.match(line)
            if mo and mo.group("dst") in alloc_types:
                ub_ty, dtype = alloc_types[mo.group("dst")]
                insert_sites.append(
                    (idx, mo.group("indent"), mo.group("dst"), ub_ty, dtype)
                )

        if not insert_sites:
            return None

        line_idx, ind, src_ub, ub_ty, dtype = rng.choice(insert_sites)
        new_ub = f"%mut_ub_{tag}"
        if dtype in ("f16", "f32"):
            vop = rng.choice(("hivm.hir.vrelu", "hivm.hir.vabs", "hivm.hir.vexp"))
            op_line = f"{ind}{vop} ins({src_ub} : {ub_ty}) outs({new_ub} : {ub_ty})"
        else:
            vop = rng.choice(("hivm.hir.vadd", "hivm.hir.vmul"))
            op_line = (
                f"{ind}{vop} ins({src_ub}, {src_ub} : {ub_ty}, {ub_ty}) "
                f"outs({new_ub} : {ub_ty})"
            )

        replaced = self._replace_downstream_uses(lines, line_idx + 1, src_ub, new_ub)
        if replaced == 0:
            return None

        snippet = [f"{ind}{new_ub} = memref.alloc() : {ub_ty}", op_line]
        updated = lines[: line_idx + 1] + snippet + lines[line_idx + 1 :]
        return "\n".join(updated) + "\n"
