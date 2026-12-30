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

"""Unit and integration tests for bishengir-compile-stress."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import textwrap
import unittest

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from generator import GeneratorConfig, MLIRStressGenerator, TTADAPTER_TOPOLOGIES
from mutator import MLIRCorpusMutator, SeedCase, extract_run_flags_from_seed, load_seed_corpus
from ods_specs import build_default_op_registry, scan_ods_operations
from runner import (
    BiShengIRStressRunner,
    OUTCOME_COMPILE_ERROR,
    OUTCOME_CRASH,
    OUTCOME_PASS,
    StressCampaignConfig,
    classify_process_outcome,
    normalize_env_overrides,
)


class TestODSSpecsAndGenerator(unittest.TestCase):
    def test_ods_scanner_discovers_hfusion_and_hivm_ops(self) -> None:
        discovered = scan_ods_operations(REPO_ROOT)
        self.assertIn("hfusion.cast", discovered["hfusion"])
        self.assertIn("hfusion.elemwise_unary", discovered["hfusion"])
        self.assertIn("hivm.hir.vadd", discovered["hivm"])
        self.assertIn("memref.reinterpret_cast", discovered["memref"])
        self.assertIn("scf.for", discovered["scf"])

    def test_ttadapter_topologies_generate_well_formed_envelopes(self) -> None:
        for topo in TTADAPTER_TOPOLOGIES:
            cfg = GeneratorConfig(
                profile="ttadapter",
                min_chain_len=5,
                max_chain_len=8,
                topology=topo,
            )
            gen = MLIRStressGenerator(config=cfg)
            prog = gen.generate(seed=100 + len(topo))
            self.assertEqual(prog.profile, "ttadapter")
            self.assertEqual(prog.topology, topo)
            self.assertIn('global_kernel = "local"', prog.mlir_text)
            self.assertIn("memref.reinterpret_cast", prog.mlir_text)
            self.assertIn("bufferization.to_tensor", prog.mlir_text)
            self.assertIn("bufferization.materialize_in_destination", prog.mlir_text)
            self.assertIn("--enable-triton-kernel-compile=true", prog.recommended_flags)
            if topo == "cube_vector_mix":
                self.assertIn("linalg.matmul", prog.mlir_text)
            if topo == "tiled_scf_for":
                self.assertIn("scf.for", prog.mlir_text)
            if topo == "masked_tail_dag":
                self.assertIn("memref.subview", prog.mlir_text)
                self.assertIn("tensor.extract_slice", prog.mlir_text)

    def test_hfusion_and_hivm_profiles(self) -> None:
        hf_gen = MLIRStressGenerator(GeneratorConfig(profile="hfusion", min_chain_len=4, max_chain_len=6))
        hf_prog = hf_gen.generate(seed=42)
        self.assertIn("#hacc.function_kind<DEVICE>", hf_prog.mlir_text)
        self.assertIn("return ", hf_prog.mlir_text)

        hivm_gen = MLIRStressGenerator(GeneratorConfig(profile="hivm", min_chain_len=4, max_chain_len=6))
        hivm_prog = hivm_gen.generate(seed=43)
        self.assertIn("#hivm.address_space<gm>", hivm_prog.mlir_text)
        self.assertIn("#hivm.address_space<ub>", hivm_prog.mlir_text)
        self.assertIn("hivm.hir.load", hivm_prog.mlir_text)
        self.assertIn("hivm.hir.store", hivm_prog.mlir_text)

    def test_registry_is_non_empty(self) -> None:
        reg = build_default_op_registry()
        self.assertGreaterEqual(len(reg), 30)


class TestSynthFuzzMutator(unittest.TestCase):
    def test_extract_run_flags(self) -> None:
        sample = textwrap.dedent(
            """\
            // RUN: bishengir-compile -enable-lir-compile=false -enable-hfusion-compile=true \\
            // RUN:   -enable-triton-kernel-compile %s -o %t
            module {}
            """
        )
        flags = extract_run_flags_from_seed(sample)
        self.assertIn("-enable-lir-compile=false", flags)
        self.assertIn("-enable-hfusion-compile=true", flags)
        self.assertIn("-enable-triton-kernel-compile", flags)

    def test_mutations_preserve_ssa_wiring(self) -> None:
        seed_ir = textwrap.dedent(
            """\
            module {
              func.func @k(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %gx: i32, %gy: i32, %gz: i32, %px: i32, %py: i32, %pz: i32) attributes {global_kernel = "local"} {
                %c0 = arith.constant 0 : index
                %rc0 = memref.reinterpret_cast %arg0 to offset: [%c0], sizes: [64], strides: [1] : memref<?xf32> to memref<64xf32, strided<[1], offset: ?>>
                %ub0 = memref.alloc() : memref<64xf32>
                memref.copy %rc0, %ub0 : memref<64xf32, strided<[1], offset: ?>> to memref<64xf32>
                %t0 = bufferization.to_tensor %ub0 restrict writable : memref<64xf32>
                %t1 = arith.addf %t0, %t0 : tensor<64xf32>
                %rc1 = memref.reinterpret_cast %arg1 to offset: [%c0], sizes: [64], strides: [1] : memref<?xf32> to memref<64xf32, strided<[1], offset: ?>>
                bufferization.materialize_in_destination %t1 in writable %rc1 : (tensor<64xf32>, memref<64xf32, strided<[1], offset: ?>>) -> ()
                return
              }
            }
            """
        )
        case = SeedCase(path=Path("sample.mlir"), mlir_text=seed_ir)
        mutator = MLIRCorpusMutator(max_mutations_per_case=3)
        seen_ops = set()
        for s in range(20):
            mutated = mutator.mutate(case, seed=s, num_mutations=2)
            self.assertGreaterEqual(len(mutated.applied_mutations), 1)
            seen_ops.update(mutated.applied_mutations)
            self.assertIn("bufferization.materialize_in_destination", mutated.mlir_text)
        self.assertIn("splice_tensor_chain", seen_ops)

    def test_hivm_ub_mutation(self) -> None:
        hivm_ir = textwrap.dedent(
            """\
            module {
              func.func @k(%a: memref<16xf16, #hivm.address_space<gm>>, %b: memref<16xf16, #hivm.address_space<gm>>)
                  attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
                %ub0 = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
                hivm.hir.load ins(%a : memref<16xf16, #hivm.address_space<gm>>) outs(%ub0 : memref<16xf16, #hivm.address_space<ub>>)
                hivm.hir.store ins(%ub0 : memref<16xf16, #hivm.address_space<ub>>) outs(%b : memref<16xf16, #hivm.address_space<gm>>)
                return
              }
            }
            """
        )
        case = SeedCase(path=Path("hivm.mlir"), mlir_text=hivm_ir)
        mutator = MLIRCorpusMutator(max_mutations_per_case=2)
        mutated = mutator.mutate(case, seed=7, num_mutations=1)
        self.assertIn("splice_hivm_ub_chain", mutated.applied_mutations)
        self.assertIn("%mut_ub_", mutated.mlir_text)

    def test_load_triton_seed_corpus(self) -> None:
        triton_dir = REPO_ROOT / "bishengir" / "test" / "bishengir-compile" / "triton"
        if triton_dir.is_dir():
            seeds = load_seed_corpus([triton_dir], include_triton_only=True)
            self.assertGreater(len(seeds), 5)


class TestRunnerAndCrashOracle(unittest.TestCase):
    def test_env_normalization_and_maloc_typo_mirror(self) -> None:
        env, warnings = normalize_env_overrides({"MALOC_PERTURB_": "165"}, default_malloc_perturb=165)
        self.assertEqual(env["MALLOC_PERTURB_"], "165")
        self.assertEqual(env["MALOC_PERTURB_"], "165")
        self.assertEqual(len(warnings), 1)

        env_default, warnings_default = normalize_env_overrides({}, default_malloc_perturb=165)
        self.assertEqual(env_default["MALLOC_PERTURB_"], "165")
        self.assertEqual(warnings_default, [])

    def test_classify_process_outcomes(self) -> None:
        outcome, sig, _ = classify_process_outcome(-11, "", "")
        self.assertEqual(outcome, OUTCOME_CRASH)
        self.assertEqual(sig, "SIGSEGV")

        outcome, _, reason = classify_process_outcome(
            1, "", "Assertion `idx < size()' failed."
        )
        self.assertEqual(outcome, OUTCOME_CRASH)
        self.assertIn("Assertion", reason or "")

        outcome, _, _ = classify_process_outcome(
            1,
            "",
            "[ERROR] Cannot find hivmc under $PATH\nExternal hivmc run fails",
            allow_missing_hivmc=True,
            hir_temp_emitted=True,
        )
        self.assertEqual(outcome, OUTCOME_PASS)

        outcome, _, _ = classify_process_outcome(
            1,
            "",
            "error: 'arith.addf' op requires the same type for all operands",
            allow_missing_hivmc=True,
            hir_temp_emitted=False,
        )
        self.assertEqual(outcome, OUTCOME_COMPILE_ERROR)

    def test_mock_compiler_crash_detection_and_minimization(self) -> None:
        """Verify end-to-end runner detects crashes, passes MALLOC_PERTURB_=165, and minimizes IR."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_compiler = tmp_path / "fake-bishengir-compile"
            fake_compiler.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env python3
                    import os, sys
                    args = sys.argv[1:]
                    if "--version" in args:
                        print("bishengir-compile mock 2.0.0")
                        sys.exit(0)
                    if "--help-hidden" in args or "--help" in args:
                        print("--enable-hfusion-compile --enable-hivm-compile "
                              "--enable-triton-kernel-compile --enable-lir-compile "
                              "--verify-each --mlir-pass-pipeline-crash-reproducer")
                        sys.exit(0)
                    assert os.environ.get("MALLOC_PERTURB_") == "165", "missing MALLOC_PERTURB_"
                    mlir_files = [a for a in args if a.endswith(".mlir")]
                    content = open(mlir_files[0], encoding="utf-8").read()
                    if "bufferization.materialize_in_destination" in content:
                        sys.stderr.write("LLVM ERROR: simulated backend crash under MALLOC_PERTURB_\\n")
                        sys.exit(134)
                    sys.exit(0)
                    """
                ),
                encoding="utf-8",
            )
            fake_compiler.chmod(0o755)

            art_dir = tmp_path / "artifacts"
            cfg = StressCampaignConfig(
                compiler=fake_compiler,
                iterations=2,
                seed=99,
                mode="generate",
                profile="ttadapter",
                artifact_dir=art_dir,
                minimize_crashes=True,
                generator_config=GeneratorConfig(
                    profile="ttadapter",
                    min_chain_len=4,
                    max_chain_len=5,
                    topology="vector_dag",
                ),
            )
            runner = BiShengIRStressRunner(cfg)
            summary = runner.run()
            self.assertEqual(summary.crashes, 2)
            self.assertTrue((art_dir / "summary.json").is_file())
            self.assertEqual(len(summary.crash_cases), 2)
            repro = Path(summary.crash_cases[0].repro_script_path or "")
            self.assertTrue(repro.is_file())
            self.assertIn("MALLOC_PERTURB_=165", repro.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
