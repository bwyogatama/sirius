# Copyright 2026, Sirius Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file at the repo root for the full text.
"""GPU-free orchestration contracts; no child processes or real log directories.

These tests inspect constructed jobs, not Catch2 selection, child environment
composition, process cleanup, or GPU behavior. The executor deliberately avoids
threads: only ordering between batches, never scheduling within a batch, matters.
"""

import contextlib
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import unittest
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "sirius_unit_test_runner", REPO_ROOT / "scripts/run_unit_tests.py"
)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        patches = contextlib.ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(mock.patch.dict(os.environ, {}, clear=True))
        patches.enter_context(mock.patch.object(runner.sys, "platform", "linux"))
        self.stdout = patches.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.stderr = patches.enter_context(contextlib.redirect_stderr(io.StringIO()))
        self.launcher = patches.enter_context(
            mock.patch.object(runner, "_launcher", mock.Mock(spec=runner.Launcher))
        )
        self.discovery = patches.enter_context(
            mock.patch.object(
                runner.subprocess,
                "run",
                side_effect=AssertionError("unexpected discovery"),
            )
        )
        # Fail closed even if a future refactor bypasses the run_job mock.
        patches.enter_context(
            mock.patch.object(
                runner.subprocess,
                "Popen",
                side_effect=AssertionError("real process launch"),
            )
        )
        patches.enter_context(
            mock.patch.object(
                runner.shutil, "rmtree", side_effect=AssertionError("real log removal")
            )
        )
        self.batches = []
        self.completed = []
        self.statuses = {}
        self.interrupt = False

        def finish(job):
            self.completed.append(job.label)
            return runner.Result(
                job.label, self.statuses.get(job.label, 0), 0.0, "fake"
            )

        self.run_job = patches.enter_context(
            mock.patch.object(runner, "run_job", side_effect=finish)
        )
        test = self

        class Executor:
            def __init__(self, max_workers):
                self.max_workers = max_workers

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def map(self, function, jobs):
                jobs = list(jobs)
                test.assertEqual(self.max_workers, len(jobs))
                test.batches.append(jobs)
                for job in jobs:
                    if test.interrupt:
                        raise KeyboardInterrupt
                    yield function(job)

        patches.enter_context(mock.patch.object(runner, "ThreadPoolExecutor", Executor))

    def invoke(self, *args, gpus=None):
        with contextlib.ExitStack() as patches:
            patches.enter_context(
                mock.patch.object(runner.sys, "argv", ["run_unit_tests.py", *args])
            )
            if gpus is not None:
                patches.enter_context(
                    mock.patch.object(runner, "visible_gpus", return_value=gpus)
                )
            return runner.main()

    def jobs_by_label(self):
        jobs = [job for batch in self.batches for job in batch]
        self.assertEqual(len(jobs), len({job.label for job in jobs}))
        self.assertEqual(len(jobs), len({job.log_dir for job in jobs}))
        return {job.label: job for job in jobs}

    def assert_batch_labels(self, expected):
        self.assertEqual(
            [{job.label for job in batch} for batch in self.batches], expected
        )

    def test_failed_discovery_rejects_diagnostic_stdout_before_dispatch(self):
        self.discovery.side_effect = None
        self.discovery.return_value = subprocess.CompletedProcess(
            [],
            1,
            stdout="NVIDIA driver communication failed",
            stderr="driver unavailable",
        )
        self.assertEqual(self.invoke(), 1)
        self.discovery.assert_called_once_with(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
        self.run_job.assert_not_called()
        self.assertEqual(self.batches, [])
        self.assertIn("needs 1 GPUs, 0 visible", self.stderr.getvalue())

    def test_missing_discovery_command_dispatches_nothing(self):
        self.discovery.side_effect = OSError("nvidia-smi missing")
        self.assertEqual(self.invoke(), 1)
        self.run_job.assert_not_called()

    def test_successful_discovery_without_devices_dispatches_nothing(self):
        self.discovery.side_effect = None
        self.discovery.return_value = subprocess.CompletedProcess([], 0, stdout=" \n\t")
        self.assertEqual(self.invoke(), 1)
        self.run_job.assert_not_called()

    def test_discovery_parses_gpu_indices(self):
        self.discovery.side_effect = None
        self.discovery.return_value = subprocess.CompletedProcess(
            [], 0, stdout="2\n 7 \n"
        )
        self.assertEqual(runner.visible_gpus(), ["2", "7"])

    def test_explicit_visible_devices_bypass_discovery_including_empty_override(self):
        for visible, expected in [(" GPU-a, , GPU-b ", ["GPU-a", "GPU-b"]), ("", [])]:
            with self.subTest(visible=visible), mock.patch.dict(
                os.environ, CUDA_VISIBLE_DEVICES=visible
            ):
                self.assertEqual(runner.visible_gpus(), expected)
        self.discovery.assert_not_called()

    def test_explicit_empty_visible_devices_stops_before_dispatch(self):
        with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""):
            self.assertEqual(self.invoke(), 1)
        self.discovery.assert_not_called()
        self.run_job.assert_not_called()

    def test_gpu_requirement_stops_before_dispatch(self):
        self.assertEqual(self.invoke("--require-gpus", "2", gpus=["GPU-a"]), 1)
        self.run_job.assert_not_called()
        self.assertIn("needs 2 GPUs, 1 visible", self.stderr.getvalue())

    def test_default_single_gpu_jobs_include_hidden_fused_and_isolate_shards(self):
        self.assertEqual(self.invoke(gpus=["GPU-a"]), 0)
        self.assert_batch_labels(
            [
                {"shard-0", "shard-1"},
                {"context"},
                {"cuda_fault"},
                {"late_mat", "late_mat_fused"},
            ]
        )
        jobs = self.jobs_by_label()
        build = Path("build/release").resolve() / "test/cpp"
        for index in range(2):
            job = jobs[f"shard-{index}"]
            self.assertEqual(
                job.cmd,
                [
                    "timeout",
                    "45m",
                    str(build / "sirius_unittest"),
                    "--order",
                    "decl",
                    "--durations",
                    "yes",
                    "~[.]~[multi_gpu]~[public_context]~[whole_gpu]",
                    "--shard-count",
                    "2",
                    "--shard-index",
                    str(index),
                ],
            )
            self.assertEqual(
                job.env,
                {
                    "CUDA_VISIBLE_DEVICES": "GPU-a",
                    "SIRIUS_TEST_SINGLE_GPU": "1",
                    "SIRIUS_TEST_INTEGRATION_CONFIG": str(
                        REPO_ROOT / "test/cpp/integration/integration-shard.yaml"
                    ),
                },
            )
        selectors = {
            "context": "[public_context]~[.],[whole_gpu]~[.]",
            "cuda_fault": "[cuda_status_fault]~[multi_gpu]",
            "late_mat": "[late_mat]~[late_mat_fused],[deferred_query]~[late_mat_fused],"
            "[native_filter]~[late_mat_fused]",
            "late_mat_fused": "[late_mat_fused]",
        }
        for label, selector in selectors.items():
            job = jobs[label]
            fault = label == "cuda_fault"
            self.assertEqual(
                job.cmd,
                [
                    "timeout",
                    "10m" if fault else "20m",
                    str(
                        build
                        / ("sirius_cuda_fault_test" if fault else "sirius_unittest")
                    ),
                    "--order",
                    "decl",
                    "--durations",
                    "yes",
                    selector,
                ],
            )
            self.assertEqual(
                job.env, {"CUDA_VISIBLE_DEVICES": "GPU-a"} if fault else {}
            )
        for label, job in jobs.items():
            self.assertEqual(job.log_dir, build / "log" / label)

    def test_two_gpus_add_multi_gpu_batches_and_distribute_default_shards(self):
        self.assertEqual(
            self.invoke("--require-gpus", "2", "--", "--abort", gpus=["3", "7"]), 0
        )
        self.assert_batch_labels(
            [
                {f"shard-{i}" for i in range(4)},
                {"context"},
                {"cuda_fault", "fault_mgpu"},
                {"multi_gpu"},
                {"late_mat", "late_mat_fused"},
            ]
        )
        jobs = self.jobs_by_label()
        for index in range(4):
            job = jobs[f"shard-{index}"]
            self.assertEqual(job.env["CUDA_VISIBLE_DEVICES"], ["3", "7"][index % 2])
            self.assertEqual(
                job.cmd[-4:], ["--shard-count", "4", "--shard-index", str(index)]
            )
        self.assertEqual(
            jobs["fault_mgpu"].cmd,
            jobs["cuda_fault"].cmd[:-1] + ["[cuda_status_fault][multi_gpu]~[.]"],
        )
        self.assertEqual(jobs["multi_gpu"].cmd[-1], "[multi_gpu]~[.]")
        self.assertEqual(jobs["fault_mgpu"].env, {})
        self.assertEqual(jobs["multi_gpu"].env, {})
        for job in jobs.values():
            self.assertEqual(
                job.cmd[3:8], ["--order", "decl", "--durations", "yes", "--abort"]
            )

    def test_fault_step_is_skipped_off_linux(self):
        with mock.patch.object(runner.sys, "platform", "darwin"):
            self.assertEqual(
                self.invoke("--steps", "cuda_fault,multi_gpu", gpus=["0", "1"]), 0
            )
        self.assert_batch_labels([{"multi_gpu"}])

    def test_explicit_steps_shards_build_directory_and_catch2_options(self):
        build = Path("build/custom runner").resolve() / "test/cpp"
        self.assertEqual(
            self.invoke(
                "--build-dir",
                str(build.parent.parent),
                "--steps",
                "late_mat,shards",
                "--shards",
                "3",
                "--",
                "--order",
                "rand",
                "--durations",
                "no",
                "--rng-seed",
                "123",
                gpus=["4", "8"],
            ),
            0,
        )
        self.assert_batch_labels(
            [{"late_mat", "late_mat_fused"}, {"shard-0", "shard-1", "shard-2"}]
        )
        jobs = self.jobs_by_label()
        for job in jobs.values():
            self.assertEqual(job.cmd[2], str(build / "sirius_unittest"))
            self.assertEqual(
                job.cmd[3:9],
                ["--order", "rand", "--durations", "no", "--rng-seed", "123"],
            )
            self.assertEqual(job.cmd.count("--order"), 1)
            self.assertEqual(job.cmd.count("--durations"), 1)
            self.assertEqual(job.log_dir, build / "log" / job.label)
        for index in range(3):
            self.assertEqual(
                jobs[f"shard-{index}"].cmd[-4:],
                ["--shard-count", "3", "--shard-index", str(index)],
            )
            self.assertEqual(
                jobs[f"shard-{index}"].env["CUDA_VISIBLE_DEVICES"],
                ["4", "8"][index % 2],
            )

    def test_unspecified_catch2_default_is_kept_when_other_option_is_overridden(self):
        for supplied, expected in [
            (["--order", "rand"], ["--durations", "yes", "--order", "rand"]),
            (["--durations", "no"], ["--order", "decl", "--durations", "no"]),
        ]:
            with self.subTest(supplied=supplied):
                self.batches.clear()
                self.assertEqual(
                    self.invoke("--steps", "context", "--", *supplied, gpus=["0"]), 0
                )
                self.assertEqual(self.batches[0][0].cmd[3:-1], expected)

    def test_failed_shard_finishes_batch_and_stops_all_later_steps(self):
        for status in (1, 124):
            with self.subTest(status=status):
                self.batches.clear()
                self.completed.clear()
                self.statuses = {"shard-0": status}
                self.assertEqual(self.invoke(gpus=["0", "1"]), 1)
                expected = {f"shard-{i}" for i in range(4)}
                self.assert_batch_labels([expected])
                self.assertCountEqual(self.completed, expected)
                self.launcher.cancel.assert_not_called()

    def test_failed_fault_batch_finishes_sibling_and_stops_later_steps(self):
        self.statuses = {"cuda_fault": 2}
        self.assertEqual(
            self.invoke("--steps", "cuda_fault,multi_gpu,late_mat", gpus=["0", "1"]), 1
        )
        self.assert_batch_labels([{"cuda_fault", "fault_mgpu"}])
        self.assertCountEqual(self.completed, ["cuda_fault", "fault_mgpu"])

    def test_failed_hidden_fused_job_sets_overall_failure(self):
        self.statuses = {"late_mat_fused": 1}
        self.assertEqual(self.invoke("--steps", "late_mat,context", gpus=["0"]), 1)
        self.assert_batch_labels([{"late_mat", "late_mat_fused"}])
        self.assertCountEqual(self.completed, ["late_mat", "late_mat_fused"])

    def test_interrupt_cancels_isolated_launcher_and_stops_later_steps(self):
        self.interrupt = True
        self.assertEqual(self.invoke(gpus=["0"]), 130)
        self.launcher.cancel.assert_called_once_with()
        self.assert_batch_labels([{"shard-0", "shard-1"}])

    def test_unknown_step_rejected_before_discovery_or_dispatch(self):
        with self.assertRaises(SystemExit) as raised:
            self.invoke("--steps", "shards,unknown")
        self.assertEqual(raised.exception.code, 2)
        self.discovery.assert_not_called()
        self.run_job.assert_not_called()


if __name__ == "__main__":
    unittest.main()
