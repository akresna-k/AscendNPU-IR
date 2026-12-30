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

"""Stress execution harness, flag fuzzer, crash oracle, and reproducer reducer.

Exclusively targets `bishengir-compile` with configurable CLI flags, randomized
optimization flag combinations, and environment variable injection (defaulting
to glibc heap perturbation `MALLOC_PERTURB_=165`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
import time
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

try:
    from .generator import GeneratedProgram, GeneratorConfig, MLIRStressGenerator
    from .mutator import MLIRCorpusMutator, SeedCase, load_seed_corpus
except ImportError:
    from generator import (  # type: ignore[no-redef]
        GeneratedProgram,
        GeneratorConfig,
        MLIRStressGenerator,
    )
    from mutator import (  # type: ignore[no-redef]
        MLIRCorpusMutator,
        SeedCase,
        load_seed_corpus,
    )


OUTCOME_PASS = "PASS"
OUTCOME_COMPILE_ERROR = "COMPILE_ERROR"
OUTCOME_CRASH = "CRASH"
OUTCOME_TIMEOUT = "TIMEOUT"

_ICE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"Assertion `.*' failed", re.IGNORECASE),
    re.compile(r"Assertion failed:", re.IGNORECASE),
    re.compile(r"LLVM ERROR:"),
    re.compile(r"UNREACHABLE executed"),
    re.compile(r"PLEASE submit a bug report"),
    re.compile(r"Stack dump:"),
    re.compile(r"Segmentation fault"),
    re.compile(r"AddressSanitizer:"),
    re.compile(r"UndefinedBehaviorSanitizer:"),
    re.compile(r"LeakSanitizer:"),
    re.compile(r"ThreadSanitizer:"),
    re.compile(r"double free or corruption"),
    re.compile(r"munmap_chunk\(\): invalid pointer"),
    re.compile(r"malloc\(\): (?:corrupted|memory corruption|invalid)"),
    re.compile(r"free\(\): invalid (?:pointer|size|next size)"),
    re.compile(r"corrupted size vs\. prev_size"),
)

_OPT_FLAG_TOKEN_RE = re.compile(r"--([A-Za-z0-9][A-Za-z0-9_-]*)")


@dataclass
class CompilerCapabilities:
    """Detected CLI flags and downstream backend availability for bishengir-compile."""

    binary_path: Path
    version_text: str
    supported_options: FrozenSet[str]
    has_external_hivmc: bool

    def supports(self, flag: str) -> bool:
        """Check whether `--flag` (or `-flag=...`) is accepted by this binary."""
        clean = flag.lstrip("-")
        name = clean.split("=", 1)[0]
        return name in self.supported_options


@dataclass
class CaseExecutionResult:
    """Outcome of running bishengir-compile on one generated or mutated case."""

    case_id: int
    seed: int
    source_kind: str  # 'generated' | 'mutated'
    profile: str
    topology: str
    outcome: str  # PASS | COMPILE_ERROR | CRASH | TIMEOUT
    returncode: Optional[int]
    signal_name: Optional[str]
    crash_reason: Optional[str]
    elapsed_ms: float
    command: List[str]
    env_overrides: Dict[str, str]
    saved_mlir_path: Optional[str] = None
    repro_script_path: Optional[str] = None
    stderr_snippet: str = ""


@dataclass
class StressCampaignConfig:
    """Configuration for a bishengir-compile stress campaign."""

    compiler: Path
    iterations: int = 50
    seed: int = 2025
    mode: str = "hybrid"  # 'generate' | 'mutate' | 'hybrid'
    profile: str = "ttadapter"  # 'ttadapter' | 'hfusion' | 'hivm' | 'any'
    corpus_dirs: List[Path] = field(default_factory=list)
    triton_corpus_only: bool = True
    extra_flags: List[str] = field(default_factory=list)
    fuzz_flags: bool = True
    verify_each: bool = True
    env_overrides: Dict[str, str] = field(default_factory=dict)
    default_malloc_perturb: Optional[int] = 165
    randomize_malloc_perturb: bool = False
    timeout_sec: float = 30.0
    jobs: int = 1
    allow_missing_hivmc: bool = True
    enable_lir_compile: bool = False
    artifact_dir: Optional[Path] = None
    save_compile_errors: bool = False
    save_all: bool = False
    minimize_crashes: bool = True
    generator_config: GeneratorConfig = field(default_factory=GeneratorConfig)


@dataclass
class StressCampaignSummary:
    """Aggregated statistics from a completed stress campaign."""

    total_cases: int
    passed: int
    compile_errors: int
    crashes: int
    timeouts: int
    elapsed_sec: float
    compiler_path: str
    compiler_version: str
    artifact_dir: Optional[str]
    op_histogram: Dict[str, int] = field(default_factory=dict)
    mutation_histogram: Dict[str, int] = field(default_factory=dict)
    crash_cases: List[CaseExecutionResult] = field(default_factory=list)


def resolve_compiler_binary(
    explicit_path: Optional[str] = None,
    repo_root: Optional[Path] = None,
) -> Path:
    """Locate `bishengir-compile` from CLI path, env, build tree, PATH, or wheel."""
    candidates: List[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path).expanduser())

    env_bin = os.environ.get("BISHENGIR_COMPILE")
    if env_bin:
        candidates.append(Path(env_bin).expanduser())

    if repo_root is not None:
        candidates.append(repo_root / "build" / "bin" / "bishengir-compile")
        candidates.append(
            repo_root / "build" / "install" / "bin" / "bishengir-compile"
        )

    which_bin = shutil.which("bishengir-compile")
    if which_bin:
        candidates.append(Path(which_bin))

    for pkg_name in ("ascendnpuir", "npuir"):
        try:
            spec = importlib.util.find_spec(pkg_name)
        except (ImportError, ValueError):
            spec = None
        if spec and spec.origin:
            candidates.append(Path(spec.origin).parent / "bin" / "bishengir-compile")

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()

    searched = ", ".join(str(c) for c in candidates) or "<none>"
    raise FileNotFoundError(
        f"Could not locate executable `bishengir-compile` (checked: {searched}). "
        "Pass `--compiler /path/to/bishengir-compile` or set BISHENGIR_COMPILE."
    )


def normalize_env_overrides(
    raw_env: Dict[str, str],
    default_malloc_perturb: Optional[int] = 165,
) -> Tuple[Dict[str, str], List[str]]:
    """Normalize environment variables and guard against `MALOC_PERTURB_` typo."""
    normalized = dict(raw_env)
    warnings: List[str] = []

    if "MALOC_PERTURB_" in normalized and "MALLOC_PERTURB_" not in normalized:
        normalized["MALLOC_PERTURB_"] = normalized["MALOC_PERTURB_"]
        warnings.append(
            "Detected `MALOC_PERTURB_` (single 'L'); automatically mirrored to "
            f"glibc `MALLOC_PERTURB_={normalized['MALLOC_PERTURB_']}`."
        )

    if (
        default_malloc_perturb is not None
        and "MALLOC_PERTURB_" not in normalized
    ):
        normalized["MALLOC_PERTURB_"] = str(default_malloc_perturb)

    return normalized, warnings


def probe_compiler_capabilities(binary_path: Path) -> CompilerCapabilities:
    """Inspect `bishengir-compile --version` and `--help-hidden` once."""
    ver_proc = subprocess.run(
        [str(binary_path), "--version"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    version_text = (ver_proc.stdout or ver_proc.stderr).strip()

    help_proc = subprocess.run(
        [str(binary_path), "--help-hidden"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    help_out = (help_proc.stdout or "") + "\n" + (help_proc.stderr or "")
    if not help_out.strip():
        help_proc2 = subprocess.run(
            [str(binary_path), "--help"],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        help_out = (help_proc2.stdout or "") + "\n" + (help_proc2.stderr or "")

    options: Set[str] = {m.group(1) for m in _OPT_FLAG_TOKEN_RE.finditer(help_out)}
    has_hivmc = shutil.which("hivmc") is not None
    return CompilerCapabilities(
        binary_path=binary_path,
        version_text=version_text,
        supported_options=frozenset(options),
        has_external_hivmc=has_hivmc,
    )


def classify_process_outcome(
    returncode: int,
    stdout: str,
    stderr: str,
    allow_missing_hivmc: bool = True,
    hir_temp_emitted: bool = False,
) -> Tuple[str, Optional[str], Optional[str]]:
    """Classify subprocess result into (outcome, signal_name, crash_reason)."""
    combined = f"{stdout}\n{stderr}"

    if returncode < 0:
        sig_num = -returncode
        try:
            sig_name = signal.Signals(sig_num).name
        except ValueError:
            sig_name = f"SIG{sig_num}"
        return OUTCOME_CRASH, sig_name, f"Terminated by signal {sig_name} ({returncode})"

    if returncode >= 128:
        sig_num = returncode - 128
        try:
            sig_name = signal.Signals(sig_num).name
        except ValueError:
            sig_name = f"EXIT_{returncode}"
        return (
            OUTCOME_CRASH,
            sig_name,
            f"Exited with signal-Indicates status {returncode} ({sig_name})",
        )

    for pattern in _ICE_PATTERNS:
        m = pattern.search(combined)
        if m:
            return OUTCOME_CRASH, None, f"Matched internal compiler crash signature: {m.group(0)}"

    if returncode == 0:
        return OUTCOME_PASS, None, None

    # Published binaries without CANN installed run the entire BiShengHIR pipeline,
    # write `--save-temps/module.hivm.opt.mlir`, and only exit 1 when invoking
    # external `hivmc` / `bisheng`. Treat verified HIR completion as PASS when enabled.
    missing_backend = (
        "Cannot find hivmc" in combined
        or "External hivmc run fails" in combined
        or "Cannot find bisheng" in combined
    )
    if allow_missing_hivmc and missing_backend and hir_temp_emitted:
        return OUTCOME_PASS, None, None

    return OUTCOME_COMPILE_ERROR, None, None


def sample_fuzzed_optimization_flags(
    rng: random.Random,
    caps: CompilerCapabilities,
    verify_each: bool = True,
) -> List[str]:
    """Sample valid optimization flags supported by `caps` to stress pass interactions."""
    flags: List[str] = []
    if verify_each and caps.supports("--verify-each"):
        flags.append("--verify-each=true")

    bool_knobs = (
        "enable-auto-multi-buffer",
        "enable-code-motion",
        "enable-ops-reorder",
        "enable-hivm-graph-sync-solver",
        "enable-hivm-inject-barrier-all-sync",
        "enable-hivm-auto-storage-align",
        "enable-hivm-global-workspace-reuse",
        "enable-hivm-auto-cv-balance",
        "enable-loop-invariant-promotion",
    )
    for knob in bool_knobs:
        if caps.supports(f"--{knob}") and rng.random() < 0.35:
            val = "true" if rng.random() < 0.5 else "false"
            flags.append(f"--{knob}={val}")

    if caps.supports("--plan-memory-strategy") and rng.random() < 0.35:
        strategy = rng.choice(("default", "largest-first"))
        flags.append(f"--plan-memory-strategy={strategy}")

    if caps.supports("--limit-auto-multi-buffer-buffer") and rng.random() < 0.25:
        mb = rng.choice(("no-limit", "only-cube", "only-vector"))
        flags.append(f"--limit-auto-multi-buffer-buffer={mb}")

    return flags


class BiShengIRStressRunner:
    """Orchestrates random generation, corpus mutation, and bishengir-compile runs."""

    def __init__(self, config: StressCampaignConfig) -> None:
        self.config = config
        self.capabilities = probe_compiler_capabilities(config.compiler)
        self.base_env, self.env_warnings = normalize_env_overrides(
            config.env_overrides,
            default_malloc_perturb=config.default_malloc_perturb,
        )
        gen_cfg = config.generator_config
        gen_cfg.profile = config.profile
        self.generator = MLIRStressGenerator(config=gen_cfg)
        self.mutator = MLIRCorpusMutator()
        self.seeds: List[SeedCase] = []
        if config.mode in ("mutate", "hybrid") and config.corpus_dirs:
            self.seeds = load_seed_corpus(
                config.corpus_dirs,
                include_triton_only=config.triton_corpus_only,
            )

    def _build_case_flags(
        self,
        recommended_flags: Sequence[str],
        rng: random.Random,
    ) -> List[str]:
        flags: List[str] = []
        seen_keys: Set[str] = set()

        def _add_if_supported(raw_flag: str, require_supported: bool = True) -> None:
            key = raw_flag.lstrip("-").split("=", 1)[0]
            if key in seen_keys:
                return
            if require_supported and not self.capabilities.supports(raw_flag):
                return
            seen_keys.add(key)
            normalized = raw_flag if raw_flag.startswith("--") else f"-{raw_flag.lstrip('-')}"
            flags.append(normalized)

        for rf in recommended_flags:
            # Skip target-specific flags if the local binary lacks that target family,
            # while keeping core pipeline flags.
            _add_if_supported(rf, require_supported=True)

        if not self.config.enable_lir_compile and self.capabilities.supports(
            "--enable-lir-compile"
        ):
            _add_if_supported("--enable-lir-compile=false", require_supported=True)

        if self.config.fuzz_flags:
            for ff in sample_fuzzed_optimization_flags(
                rng, self.capabilities, verify_each=self.config.verify_each
            ):
                _add_if_supported(ff, require_supported=True)
        elif self.config.verify_each and self.capabilities.supports("--verify-each"):
            _add_if_supported("--verify-each=true", require_supported=True)

        # Always append user-requested extra flags verbatim.
        for uf in self.config.extra_flags:
            flags.append(uf)

        return flags

    def _prepare_case(
        self, case_id: int
    ) -> Tuple[int, str, str, str, str, List[str], Dict[str, int], List[str]]:
        """Create one (seed, source_kind, profile, topology, mlir_text, flags, ops, muts)."""
        case_seed = self.config.seed + case_id
        rng = random.Random(case_seed)

        use_mutation = False
        if self.config.mode == "mutate":
            if not self.seeds:
                raise RuntimeError(
                    "Mutate mode requested, but no valid `.mlir` seeds were found in corpus_dirs."
                )
            use_mutation = True
        elif self.config.mode == "hybrid" and self.seeds:
            use_mutation = rng.random() < 0.45

        if use_mutation:
            chosen_seed = rng.choice(self.seeds)
            mutated = self.mutator.mutate(chosen_seed, seed=case_seed)
            rec_flags = mutated.inferred_flags or [
                "--enable-hfusion-compile=true",
                "--enable-hivm-compile=true",
                "--enable-triton-kernel-compile=true",
            ]
            flags = self._build_case_flags(rec_flags, rng)
            return (
                case_seed,
                "mutated",
                "corpus",
                chosen_seed.path.stem,
                mutated.mlir_text,
                flags,
                {},
                mutated.applied_mutations,
            )

        prog: GeneratedProgram = self.generator.generate(case_seed)
        flags = self._build_case_flags(prog.recommended_flags, rng)
        return (
            case_seed,
            "generated",
            prog.profile,
            prog.topology,
            prog.mlir_text,
            flags,
            prog.op_counts,
            [],
        )

    def _invoke_compiler(
        self,
        mlir_text: str,
        flags: Sequence[str],
        case_env: Dict[str, str],
    ) -> Tuple[str, Optional[int], Optional[str], Optional[str], str, str, float, List[str]]:
        """Execute bishengir-compile on `mlir_text` inside an isolated temp directory."""
        with tempfile.TemporaryDirectory(prefix="bishengir_stress_") as tmp:
            tmp_path = Path(tmp)
            in_file = tmp_path / "input.mlir"
            out_file = tmp_path / "output.bin"
            temps_dir = tmp_path / "temps"
            in_file.write_text(mlir_text, encoding="utf-8")

            cmd = [str(self.config.compiler), *flags]
            use_save_temps = (
                self.config.allow_missing_hivmc
                and not self.capabilities.supports("--enable-lir-compile")
                and self.capabilities.supports("--save-temps")
                and not any(f.startswith("--save-temps") for f in flags)
            )
            if use_save_temps:
                cmd.append(f"--save-temps={temps_dir}")
            cmd.extend([str(in_file), "-o", str(out_file)])

            merged_env = dict(os.environ)
            compiler_bin_dir = str(self.config.compiler.parent)
            existing_path = merged_env.get("PATH", "")
            merged_env["PATH"] = (
                f"{compiler_bin_dir}{os.pathsep}{existing_path}"
                if existing_path
                else compiler_bin_dir
            )
            merged_env.update(case_env)

            t0 = time.monotonic()
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    env=merged_env,
                    timeout=self.config.timeout_sec,
                    check=False,
                )
                elapsed_ms = (time.monotonic() - t0) * 1000.0
            except subprocess.TimeoutExpired as exc:
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                out_s = (
                    exc.stdout.decode("utf-8", errors="replace")
                    if isinstance(exc.stdout, bytes)
                    else (exc.stdout or "")
                )
                err_s = (
                    exc.stderr.decode("utf-8", errors="replace")
                    if isinstance(exc.stderr, bytes)
                    else (exc.stderr or "")
                )
                return (
                    OUTCOME_TIMEOUT,
                    None,
                    "TIMEOUT",
                    f"Timed out after {self.config.timeout_sec:.1f}s",
                    out_s,
                    err_s,
                    elapsed_ms,
                    cmd,
                )

            hir_emitted = (temps_dir / "module.hivm.opt.mlir").is_file() or out_file.is_file()
            outcome, sig_name, crash_reason = classify_process_outcome(
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                allow_missing_hivmc=self.config.allow_missing_hivmc,
                hir_temp_emitted=hir_emitted,
            )
            return (
                outcome,
                proc.returncode,
                sig_name,
                crash_reason,
                proc.stdout,
                proc.stderr,
                elapsed_ms,
                cmd,
            )

    def minimize_crashing_ir(
        self,
        mlir_text: str,
        flags: Sequence[str],
        case_env: Dict[str, str],
    ) -> str:
        """Greedily prune unused pure single-line SSA operations while preserving CRASH."""
        lines = mlir_text.splitlines()
        ssa_def_re = re.compile(r"^\s*(%[A-Za-z0-9_.$]+)\s*=\s*(?:arith|math|hfusion|linalg|tensor)\.")
        changed = True
        max_rounds = 3
        round_idx = 0

        while changed and round_idx < max_rounds:
            changed = False
            round_idx += 1
            i = len(lines) - 1
            while i >= 0:
                m = ssa_def_re.match(lines[i])
                if not m or "{" in lines[i] or "}" in lines[i]:
                    i -= 1
                    continue
                ssa = m.group(1)
                token_re = re.compile(rf"(?<![A-Za-z0-9_.$]){re.escape(ssa)}(?![A-Za-z0-9_.$])")
                used_later = any(token_re.search(lines[j]) for j in range(i + 1, len(lines)))
                if used_later:
                    i -= 1
                    continue
                candidate_lines = lines[:i] + lines[i + 1 :]
                cand_text = "\n".join(candidate_lines) + "\n"
                outcome, *_ = self._invoke_compiler(cand_text, flags, case_env)
                if outcome == OUTCOME_CRASH:
                    lines = candidate_lines
                    changed = True
                i -= 1

        return "\n".join(lines) + "\n"

    def _save_case_artifacts(
        self,
        result: CaseExecutionResult,
        mlir_text: str,
        flags: Sequence[str],
        stdout: str,
        stderr: str,
    ) -> None:
        if self.config.artifact_dir is None:
            return
        art_dir = self.config.artifact_dir
        art_dir.mkdir(parents=True, exist_ok=True)
        stem = f"case_{result.case_id:05d}_seed{result.seed}_{result.outcome.lower()}"

        final_ir = mlir_text
        if result.outcome == OUTCOME_CRASH and self.config.minimize_crashes:
            final_ir = self.minimize_crashing_ir(mlir_text, flags, result.env_overrides)

        mlir_file = art_dir / f"{stem}.mlir"
        repro_file = art_dir / f"{stem}.repro.sh"
        meta_file = art_dir / f"{stem}.meta.json"

        mlir_file.write_text(final_ir, encoding="utf-8")

        env_exports = " ".join(
            f"{k}={shlex.quote(v)}" for k, v in sorted(result.env_overrides.items())
        )
        quoted_flags = " ".join(shlex.quote(f) for f in flags)
        repro_Flag = ""
        if self.capabilities.supports("--mlir-pass-pipeline-crash-reproducer"):
            repro_Flag = (
                f" --mlir-pass-pipeline-crash-reproducer={shlex.quote(str(art_dir / (stem + '.pipeline_repro.mlir')))}"
            )
        repro_script = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f"env {env_exports} {shlex.quote(str(self.config.compiler))} "
            f"{quoted_flags}{repro_Flag} {shlex.quote(str(mlir_file))} -o /tmp/{stem}.out\n"
        )
        repro_file.write_text(repro_script, encoding="utf-8")
        repro_file.chmod(0o755)

        result.saved_mlir_path = str(mlir_file)
        result.repro_script_path = str(repro_file)

        meta = {
            **asdict(result),
            "stdout": stdout[-4000:],
            "stderr": stderr[-4000:],
        }
        meta_file.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    def _execute_one(
        self, case_id: int
    ) -> Tuple[CaseExecutionResult, Dict[str, int], List[str]]:
        (
            case_seed,
            source_kind,
            profile,
            topology,
            mlir_text,
            flags,
            op_counts,
            mutations,
        ) = self._prepare_case(case_id)

        case_env = dict(self.base_env)
        if self.config.randomize_malloc_perturb:
            rng = random.Random(case_seed ^ 0xA5A5)
            case_env["MALLOC_PERTURB_"] = str(rng.randint(1, 255))

        (
            outcome,
            returncode,
            sig_name,
            crash_reason,
            stdout,
            stderr,
            elapsed_ms,
            full_cmd,
        ) = self._invoke_compiler(mlir_text, flags, case_env)

        result = CaseExecutionResult(
            case_id=case_id,
            seed=case_seed,
            source_kind=source_kind,
            profile=profile,
            topology=topology,
            outcome=outcome,
            returncode=returncode,
            signal_name=sig_name,
            crash_reason=crash_reason,
            elapsed_ms=round(elapsed_ms, 2),
            command=full_cmd,
            env_overrides=case_env,
            stderr_snippet=(stderr or stdout).strip()[-400:],
        )

        should_save = (
            self.config.save_all
            or outcome in (OUTCOME_CRASH, OUTCOME_TIMEOUT)
            or (self.config.save_compile_errors and outcome == OUTCOME_COMPILE_ERROR)
        )
        if should_save:
            self._save_case_artifacts(result, mlir_text, flags, stdout, stderr)

        return result, op_counts, mutations

    def run(self) -> StressCampaignSummary:
        """Run the configured stress campaign and return aggregated results."""
        t_start = time.monotonic()
        passed = 0
        compile_errors = 0
        crashes = 0
        timeouts = 0
        op_hist: Dict[str, int] = {}
        mut_hist: Dict[str, int] = {}
        crash_cases: List[CaseExecutionResult] = []

        if self.config.jobs <= 1:
            results = [
                self._execute_one(idx) for idx in range(self.config.iterations)
            ]
        else:
            results = []
            with ThreadPoolExecutor(max_workers=self.config.jobs) as pool:
                futures = {
                    pool.submit(self._execute_one, idx): idx
                    for idx in range(self.config.iterations)
                }
                for fut in as_completed(futures):
                    results.append(fut.result())
            results.sort(key=lambda item: item[0].case_id)

        for res, ops, muts in results:
            for k, v in ops.items():
                op_hist[k] = op_hist.get(k, 0) + v
            for m in muts:
                mut_hist[m] = mut_hist.get(m, 0) + 1

            if res.outcome == OUTCOME_PASS:
                passed += 1
            elif res.outcome == OUTCOME_COMPILE_ERROR:
                compile_errors += 1
            elif res.outcome == OUTCOME_CRASH:
                crashes += 1
                crash_cases.append(res)
            elif res.outcome == OUTCOME_TIMEOUT:
                timeouts += 1
                crash_cases.append(res)

        elapsed_sec = round(time.monotonic() - t_start, 3)
        summary = StressCampaignSummary(
            total_cases=self.config.iterations,
            passed=passed,
            compile_errors=compile_errors,
            crashes=crashes,
            timeouts=timeouts,
            elapsed_sec=elapsed_sec,
            compiler_path=str(self.config.compiler),
            compiler_version=self.capabilities.version_text,
            artifact_dir=(
                str(self.config.artifact_dir) if self.config.artifact_dir else None
            ),
            op_histogram=dict(sorted(op_hist.items())),
            mutation_histogram=dict(sorted(mut_hist.items())),
            crash_cases=crash_cases,
        )

        if self.config.artifact_dir is not None:
            self.config.artifact_dir.mkdir(parents=True, exist_ok=True)
            summary_path = self.config.artifact_dir / "summary.json"
            summary_path.write_text(
                json.dumps(asdict(summary), indent=2) + "\n",
                encoding="utf-8",
            )

        return summary
