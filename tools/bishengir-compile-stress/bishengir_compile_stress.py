#!/usr/bin/env python3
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

"""CLI entrypoint for `bishengir-compile` MLIR stress testing.

Subcommands:
  - `run`: run a generation + corpus-mutation stress campaign on `bishengir-compile`
  - `generate`: emit random `ttadapter` / `hfusion` / `hivm` MLIR programs
  - `mutate`: apply SynthFuzz-style type-preserving mutations to a seed `.mlir`
  - `ods-coverage`: scan in-tree `.td`/`.yaml` dialect definitions and report op coverage
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Sequence

from generator import GeneratorConfig, MLIRStressGenerator, TTADAPTER_TOPOLOGIES
from mutator import MLIRCorpusMutator, load_seed_corpus
from ods_specs import (
    ALL_TENSOR_DTYPES,
    covered_generator_ops,
    scan_ods_operations,
)
from runner import (
    BiShengIRStressRunner,
    StressCampaignConfig,
    resolve_compiler_binary,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _parse_env_pairs(pairs: Sequence[str]) -> Dict[str, str]:
    env_map: Dict[str, str] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE for --env, got {item!r}")
        key, val = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Empty environment variable name in {item!r}")
        env_map[key] = val
    return env_map


def _cmd_generate(args: argparse.Namespace) -> int:
    cfg = GeneratorConfig(
        profile=args.profile,
        min_chain_len=args.min_ops,
        max_chain_len=args.max_ops,
        allow_unaligned_shapes=not args.aligned_only,
        allow_control_flow=not args.no_scf,
        allow_cube_vector_mix=not args.no_cube,
        topology=args.topology,
    )
    gen = MLIRStressGenerator(config=cfg)

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for i in range(args.count):
            prog = gen.generate(args.seed + i)
            target = out_dir / f"{prog.profile}_{prog.topology}_seed{prog.seed}.mlir"
            target.write_text(prog.mlir_text, encoding="utf-8")
        print(f"Generated {args.count} MLIR module(s) in {out_dir}")
        return 0

    for i in range(args.count):
        prog = gen.generate(args.seed + i)
        if args.count > 1:
            print(f"// === Case {i} (seed={prog.seed}, topology={prog.topology}) ===")
        sys.stdout.write(prog.mlir_text)
    return 0


def _cmd_mutate(args: argparse.Namespace) -> int:
    seeds = load_seed_corpus([Path(p) for p in args.corpus], include_triton_only=False)
    if not seeds:
        print("Error: no eligible single-module `.mlir` seeds found.", file=sys.stderr)
        return 1
    mutator = MLIRCorpusMutator(max_mutations_per_case=args.mutations)
    chosen = seeds[args.seed % len(seeds)]
    mutated = mutator.mutate(chosen, seed=args.seed, num_mutations=args.mutations)
    print(
        f"// Source seed: {chosen.path}\n"
        f"// Applied mutations: {', '.join(mutated.applied_mutations) or 'none'}"
    )
    sys.stdout.write(mutated.mlir_text)
    return 0


def _cmd_ods_coverage(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve() if args.repo_root else _repo_root()
    discovered = scan_ods_operations(root)
    gen_ops = covered_generator_ops()

    report: Dict[str, object] = {}
    for dialect, ops in sorted(discovered.items()):
        covered = sorted(ops & gen_ops)
        report[dialect] = {
            "defined_in_ods": len(ops),
            "covered_by_generator": len(covered),
            "sample_covered": covered[:25],
        }
    print(json.dumps(report, indent=2))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    root = _repo_root()
    try:
        compiler_path = resolve_compiler_binary(args.compiler, repo_root=root)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    try:
        env_overrides = _parse_env_pairs(args.env)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.corpus:
        corpus_dirs = [Path(p) for p in args.corpus]
    else:
        default_triton = root / "bishengir" / "test" / "bishengir-compile" / "triton"
        default_all = root / "bishengir" / "test" / "bishengir-compile"
        corpus_dirs = (
            [default_triton]
            if args.profile == "ttadapter" and default_triton.is_dir()
            else ([default_all] if default_all.is_dir() else [])
        )

    gen_cfg = GeneratorConfig(
        profile=args.profile,
        min_chain_len=args.min_ops,
        max_chain_len=args.max_ops,
        allow_unaligned_shapes=not args.aligned_only,
        allow_control_flow=not args.no_scf,
        allow_cube_vector_mix=not args.no_cube,
        topology=args.topology,
    )

    default_perturb = None if args.no_default_malloc_perturb else args.malloc_perturb
    artifact_dir = Path(args.artifact_dir) if args.artifact_dir else None

    campaign_cfg = StressCampaignConfig(
        compiler=compiler_path,
        iterations=args.iterations,
        seed=args.seed,
        mode=args.mode,
        profile=args.profile,
        corpus_dirs=corpus_dirs,
        triton_corpus_only=(args.profile == "ttadapter" and not args.all_corpus),
        extra_flags=list(args.extra_flag),
        fuzz_flags=not args.no_fuzz_flags,
        verify_each=not args.no_verify_each,
        env_overrides=env_overrides,
        default_malloc_perturb=default_perturb,
        randomize_malloc_perturb=args.randomize_malloc_perturb,
        timeout_sec=args.timeout,
        jobs=args.jobs,
        allow_missing_hivmc=not args.strict_exit_code,
        enable_lir_compile=args.enable_lir_compile,
        artifact_dir=artifact_dir,
        save_compile_errors=args.save_compile_errors,
        save_all=args.save_all,
        minimize_crashes=not args.no_minimize,
        generator_config=gen_cfg,
    )

    runner = BiShengIRStressRunner(campaign_cfg)
    for warning in runner.env_warnings:
        print(f"[WARN] {warning}", file=sys.stderr)

    print(
        f"[INFO] Compiler: {runner.capabilities.binary_path}\n"
        f"[INFO] Mode: {campaign_cfg.mode} | Profile: {campaign_cfg.profile} | "
        f"Iterations: {campaign_cfg.iterations} | Seeds loaded: {len(runner.seeds)}\n"
        f"[INFO] Env overrides: {runner.base_env}"
    )

    summary = runner.run()
    print(
        f"\n=== bishengir-compile Stress Summary ===\n"
        f"Total cases    : {summary.total_cases}\n"
        f"Passed         : {summary.passed}\n"
        f"Compile errors : {summary.compile_errors}\n"
        f"Crashes / ICEs : {summary.crashes}\n"
        f"Timeouts       : {summary.timeouts}\n"
        f"Elapsed        : {summary.elapsed_sec:.2f}s"
    )
    if summary.artifact_dir:
        print(f"Artifacts      : {summary.artifact_dir}")

    if summary.crash_cases:
        print("\nFailure / Crash Details:", file=sys.stderr)
        for item in summary.crash_cases[:10]:
            print(
                f"  - case #{item.case_id} (seed={item.seed}, {item.outcome}): "
                f"{item.crash_reason or item.signal_name} "
                f"[repro: {item.repro_script_path or 'not saved'}]",
                file=sys.stderr,
            )
        return 1

    if args.fail_on_compile_error and summary.compile_errors > 0:
        return 1
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bishengir_compile_stress",
        description="MLIR-Forge + SynthFuzz stress test tool for bishengir-compile.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # --- run ---
    p_run = sub.add_parser(
        "run", help="Run stress test campaign against bishengir-compile."
    )
    p_run.add_argument(
        "--compiler",
        help="Path to bishengir-compile executable (auto-detected if omitted).",
    )
    p_run.add_argument(
        "-n", "--iterations", type=int, default=50, help="Number of stress cases."
    )
    p_run.add_argument("--seed", type=int, default=2025, help="Base PRNG seed.")
    p_run.add_argument(
        "--mode",
        choices=("generate", "mutate", "hybrid"),
        default="hybrid",
        help="Input synthesis strategy (default: hybrid).",
    )
    p_run.add_argument(
        "--profile",
        choices=("ttadapter", "hfusion", "hivm", "any"),
        default="ttadapter",
        help="Target bishengir-compile IR entry profile (default: ttadapter).",
    )
    p_run.add_argument(
        "--topology",
        choices=TTADAPTER_TOPOLOGIES,
        default=None,
        help="Pin a specific ttadapter topology.",
    )
    p_run.add_argument(
        "--min-ops", type=int, default=4, help="Minimum generated op chain length."
    )
    p_run.add_argument(
        "--max-ops", type=int, default=14, help="Maximum generated op chain length."
    )
    p_run.add_argument(
        "--aligned-only",
        action="store_true",
        help="Only use 32B/512B hardware-aligned tile shapes.",
    )
    p_run.add_argument(
        "--no-scf", action="store_true", help="Disable scf.for / scf.if generation."
    )
    p_run.add_argument(
        "--no-cube",
        action="store_true",
        help="Disable Cube+Vector linalg.matmul mix kernels.",
    )
    p_run.add_argument(
        "--corpus",
        action="append",
        default=[],
        help="Seed corpus directory or .mlir file (repeatable).",
    )
    p_run.add_argument(
        "--all-corpus",
        action="store_true",
        help="Allow non-triton seeds even when --profile=ttadapter.",
    )
    p_run.add_argument(
        "--extra-flag",
        action="append",
        default=[],
        help="Additional CLI flag forwarded verbatim to bishengir-compile (repeatable).",
    )
    p_run.add_argument(
        "--env",
        action="append",
        default=[],
        help="Environment variable KEY=VALUE for bishengir-compile (repeatable).",
    )
    p_run.add_argument(
        "--malloc-perturb",
        type=int,
        default=165,
        help="Default MALLOC_PERTURB_ byte value (default: 165).",
    )
    p_run.add_argument(
        "--no-default-malloc-perturb",
        action="store_true",
        help="Do not inject MALLOC_PERTURB_=165 unless explicitly set via --env.",
    )
    p_run.add_argument(
        "--randomize-malloc-perturb",
        action="store_true",
        help="Randomize MALLOC_PERTURB_ in [1, 255] across iterations.",
    )
    p_run.add_argument(
        "--no-fuzz-flags",
        action="store_true",
        help="Disable random optimization flag perturbation.",
    )
    p_run.add_argument(
        "--no-verify-each",
        action="store_true",
        help="Do not pass --verify-each=true.",
    )
    p_run.add_argument(
        "--enable-lir-compile",
        action="store_true",
        help="Do not pass --enable-lir-compile=false when supported.",
    )
    p_run.add_argument(
        "--strict-exit-code",
        action="store_true",
        help="Treat missing external hivmc/bisheng as COMPILE_ERROR even if HIR succeeded.",
    )
    p_run.add_argument(
        "--fail-on-compile-error",
        action="store_true",
        help="Return non-zero exit code if any case encounters a non-crash compile error.",
    )
    p_run.add_argument(
        "--timeout", type=float, default=30.0, help="Per-case timeout in seconds."
    )
    p_run.add_argument(
        "-j", "--jobs", type=int, default=1, help="Number of parallel worker threads."
    )
    p_run.add_argument(
        "--artifact-dir",
        default="/tmp/bishengir-compile-stress-artifacts",
        help="Directory to write crash reproducers and summary.json.",
    )
    p_run.add_argument(
        "--save-compile-errors",
        action="store_true",
        help="Also save reproducer bundles for non-crash compile errors.",
    )
    p_run.add_argument(
        "--save-all",
        action="store_true",
        help="Save MLIR and metadata for all executed cases.",
    )
    p_run.add_argument(
        "--no-minimize",
        action="store_true",
        help="Skip greedy op-chain minimization on crashing IR.",
    )
    p_run.set_defaults(func=_cmd_run)

    # --- generate ---
    p_gen = sub.add_parser("generate", help="Generate random MLIR module(s).")
    p_gen.add_argument(
        "--profile",
        choices=("ttadapter", "hfusion", "hivm", "any"),
        default="ttadapter",
    )
    p_gen.add_argument("--topology", choices=TTADAPTER_TOPOLOGIES, default=None)
    p_gen.add_argument("--seed", type=int, default=2025)
    p_gen.add_argument("-n", "--count", type=int, default=1)
    p_gen.add_argument("--min-ops", type=int, default=4)
    p_gen.add_argument("--max-ops", type=int, default=14)
    p_gen.add_argument("--aligned-only", action="store_true")
    p_gen.add_argument("--no-scf", action="store_true")
    p_gen.add_argument("--no-cube", action="store_true")
    p_gen.add_argument("--out-dir", default=None)
    p_gen.set_defaults(func=_cmd_generate)

    # --- mutate ---
    p_mut = sub.add_parser("mutate", help="Mutate a seed MLIR file from a corpus.")
    p_mut.add_argument(
        "--corpus",
        action="append",
        required=True,
        help="Path to seed .mlir file or directory.",
    )
    p_mut.add_argument("--seed", type=int, default=2025)
    p_mut.add_argument("--mutations", type=int, default=2)
    p_mut.set_defaults(func=_cmd_mutate)

    # --- ods-coverage ---
    p_cov = sub.add_parser(
        "ods-coverage", help="Report ODS dialect operation coverage."
    )
    p_cov.add_argument("--repo-root", default=None)
    p_cov.set_defaults(func=_cmd_ods_coverage)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
