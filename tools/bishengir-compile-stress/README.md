# `bishengir-compile` MLIR Stress Test (`MLIR-Forge` + `SynthFuzz`)

`tools/bishengir-compile-stress/` is a standalone, zero-dependency Python stress-testing framework tailored exclusively to **`bishengir-compile`**. It combines two complementary compiler-fuzzing paradigms oriented toward `memref`, `hivm`, `hfusion`, and `scf`:

1. **ODS-Oriented `GeneratableOp` Random IR Synthesis (MLIR-Forge style)**:
   - Separates dialect operation specifications ([`ods_specs.py`](ods_specs.py)) from the top-down SSA DAG / structured control-flow builder ([`generator.py`](generator.py)).
   - Synthesizes verifier-clean **`ttadapter`** input modules (`global_kernel = "local"`, `SyncBlockLockArgIdx`, `WorkspaceArgIdx`, dynamic GM->UB `memref.reinterpret_cast` / `subview` / `alloc` / `copy` / `bufferization.to_tensor` -> multi-op chains -> `materialize_in_destination`) across four topologies:
     - `vector_dag`: 1D/2D multi-consumer chains and diamond DAGs (`hfusion`, `linalg`, `arith`, `math`, `tensor`, `scf.if`, `scf.for` `iter_args`).
     - `masked_tail_dag`: dynamic tail-clamped `memref.subview` + `scf.if` zero-fill + `tensor.extract_slice`.
     - `tiled_scf_for`: outer `scf.for` tile-stepping loops stressing `AutoMultiBuffer` and `GraphSyncSolver`.
     - `cube_vector_mix`: mixed Cube+Vector (`linalg.matmul` + post-matmul vector chains) stressing `InsertLoadStoreForMixCV`, `CVPipelining`, and `PlanMemory`.
   - Also supports direct `hfusion` and `hivm` (`#hivm.address_space<gm|ub>`, `hivm.hir.*`) entry profiles.
2. **Context-Aware Parameterized Corpus Mutation (SynthFuzz style)**:
   - Mines existing `.mlir` seeds from `bishengir/test/bishengir-compile/` and applies type-preserving SSA edits ([`mutator.py`](mutator.py)): tensor op-chain splicing, value-yielding `scf.if` diamond wrapping, `scf.for` accumulator wrapping, peer op/attribute substitution, and `hivm.hir` UB buffer chain splicing.
3. **Allocator Perturbation (`MALLOC_PERTURB_=165`), Flag Fuzzing & Crash Minimization**:
   - Runs `bishengir-compile` ([`runner.py`](runner.py)) with `MALLOC_PERTURB_=165` enabled by default (plus arbitrary `--env KEY=VALUE` overrides and `--randomize-malloc-perturb`), probes `--help-hidden` to fuzz valid optimization flags (`--verify-each`, `--enable-auto-multi-buffer`, `--plan-memory-strategy`, `--enable-hivm-graph-sync-solver`, etc.), classifies signals/ICEs/assertions/timeouts, emits one-click `.repro.sh` bundles, and delta-minimizes crashing op chains.

## Quick Start

```bash
# 1. Run a hybrid (generator + triton corpus mutation) stress campaign on ttadapter inputs
#    with MALLOC_PERTURB_=165 (enabled by default) and extra flags/env vars:
python3 tools/bishengir-compile-stress/bishengir_compile_stress.py run \
  --compiler ./build/bin/bishengir-compile \
  --profile ttadapter \
  --mode hybrid \
  --iterations 100 \
  --jobs 4 \
  --env MALLOC_PERTURB_=165 \
  --extra-flag=--enable-auto-multi-buffer=true

# 2. Pure random ttadapter operation-chain generation campaign:
python3 tools/bishengir-compile-stress/bishengir_compile_stress.py run \
  --mode generate \
  --profile ttadapter \
  --iterations 50 \
  --randomize-malloc-perturb

# 3. Inspect a single generated ttadapter MLIR kernel on stdout:
python3 tools/bishengir-compile-stress/bishengir_compile_stress.py generate \
  --profile ttadapter \
  --topology cube_vector_mix \
  --seed 2025

# 4. Mutate an existing bishengir-compile triton seed:
python3 tools/bishengir-compile-stress/bishengir_compile_stress.py mutate \
  --corpus bishengir/test/bishengir-compile/triton/compile-triton-add.mlir \
  --seed 7

# 5. Report in-tree TableGen/YAML dialect op coverage:
python3 tools/bishengir-compile-stress/bishengir_compile_stress.py ods-coverage

# 6. Run the self-test suite:
python3 -m unittest discover -s tools/bishengir-compile-stress -p 'test_*.py' -v
```

## Artifact Output

When a crash, internal compiler error (`Assertion failed`, `LLVM ERROR`, `UNREACHABLE`), or timeout occurs, `--artifact-dir` (default `/tmp/bishengir-compile-stress-artifacts`) stores:
- `case_<id>_seed<seed>_crash.mlir` — minimized reproducer MLIR module
- `case_<id>_seed<seed>_crash.repro.sh` — standalone reproducer command with environment variables, flags, and `--mlir-pass-pipeline-crash-reproducer`
- `case_<id>_seed<seed>_crash.meta.json` — exit code, signal, elapsed time, and `stderr` trace
- `summary.json` — campaign pass/error/crash/timeout totals and operation/mutation histograms
