# Copyright 2026, Sirius Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file at the repo root for the full text.
"""Exercise root Makefile command forwarding without a compiler or dependencies."""

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(shutil.which("make"), "requires GNU make")
class ToolingFlagsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="sirius-make-tooling-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        shutil.copyfile(REPO_ROOT / "Makefile", self.root / "Makefile")
        (self.root / "CMakeLists.txt").touch()
        (self.root / "CMakePresets.json").touch()
        (self.root / "cmake").mkdir()
        (self.root / "cmake/CMakePresets.json").touch()
        (self.root / "sirius-duckdb").mkdir()
        self.log = self.root / "commands.jsonl"
        recorder = self.root / "record.py"
        recorder.write_text(
            "import json, os, sys\n"
            "with open(os.environ['SIRIUS_TEST_COMMAND_LOG'], 'a') as log:\n"
            "    log.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        )
        self.record_command = (
            f"{shlex.quote(sys.executable)} {shlex.quote(str(recorder))}"
        )
        # Keep the real root recipes and capture the contract delivered to the
        # independently maintained wrapper, instead of loading its dependencies.
        (self.root / "sirius-duckdb/Makefile").write_text(
            ".PHONY: sirius-release\n"
            "sirius-release:\n"
            f"\t@{self.record_command} wrapper $(EXT_FLAGS) "
            '"BUILD_DIR=$(BUILD_DIR)" "SIRIUS_INSTALL_DIR=$(SIRIUS_INSTALL_DIR)"\n'
        )

    def invoke(self, *options):
        env = {
            key: value
            for key, value in os.environ.items()
            if key
            not in {
                "MAKEFLAGS",
                "MAKE",
                "MFLAGS",
                "MAKEOVERRIDES",
                "GNUMAKEFLAGS",
                "MAKEFILES",
                "CMAKE",
                "EXT_FLAGS",
                "SIRIUS_CMAKE_FLAGS",
                "SIRIUS_WRAPPER_CMAKE_FLAGS",
                "BUILD_DIR",
                "WRAPPER_BUILD_DIR",
            }
        }
        env["SIRIUS_TEST_COMMAND_LOG"] = str(self.log)
        result = subprocess.run(
            [
                "make",
                "--no-print-directory",
                f"CMAKE={self.record_command} cmake",
                *options,
            ],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        commands = [json.loads(line) for line in self.log.read_text().splitlines()]
        configure = next(command for command in commands if "--preset" in command)
        wrapper = next(command for command in commands if command[0] == "wrapper")
        return configure, wrapper

    def test_default_launcher_reaches_engine_and_wrapper(self):
        engine, wrapper = self.invoke()
        for flag in (
            "-DCMAKE_C_COMPILER_LAUNCHER=sccache",
            "-DCMAKE_CXX_COMPILER_LAUNCHER=sccache",
        ):
            self.assertIn(flag, engine)
            self.assertIn(flag, wrapper)
        self.assertIn("-DCMAKE_CUDA_COMPILER_LAUNCHER=sccache", engine)
        self.assertIn("-DCMAKE_LINKER_TYPE=MOLD", engine)
        self.assertFalse(
            any(
                "CUDA_COMPILER_LAUNCHER" in flag or "LINKER_TYPE" in flag
                for flag in wrapper
            )
        )

    def test_empty_tooling_flags_opt_out_in_both_fresh_projects(self):
        engine, wrapper = self.invoke("SIRIUS_CMAKE_FLAGS=", "BUILD_DIR=build-fresh")
        for command in (engine, wrapper):
            self.assertFalse(
                any(
                    "COMPILER_LAUNCHER" in flag or "LINKER_TYPE" in flag
                    for flag in command
                )
            )
        self.assertIn(f"BUILD_DIR={self.root}/build-fresh/wrapper", wrapper)
        self.assertIn(
            f"SIRIUS_INSTALL_DIR={self.root}/build-fresh/release/install", wrapper
        )

    def test_wrapper_overrides_win_without_forwarding_engine_options(self):
        engine, wrapper = self.invoke(
            "SIRIUS_CMAKE_FLAGS=-DCMAKE_CXX_COMPILER_LAUNCHER=engine-cache -DSIRIUS_BUILD_TESTS=OFF",
            "EXT_FLAGS=-DCMAKE_CXX_COMPILER_LAUNCHER=wrapper-cache -DCALLER_OPTION=ON",
        )
        self.assertIn("-DSIRIUS_BUILD_TESTS=OFF", engine)
        self.assertNotIn("-DSIRIUS_BUILD_TESTS=OFF", wrapper)
        launchers = [
            flag
            for flag in wrapper
            if flag.startswith("-DCMAKE_CXX_COMPILER_LAUNCHER=")
        ]
        self.assertEqual(
            launchers,
            [
                "-DCMAKE_CXX_COMPILER_LAUNCHER=engine-cache",
                "-DCMAKE_CXX_COMPILER_LAUNCHER=wrapper-cache",
            ],
        )
        self.assertIn("-DCALLER_OPTION=ON", wrapper)

    def test_explicit_wrapper_defaults_and_build_directory_are_independent(self):
        engine, wrapper = self.invoke(
            "SIRIUS_WRAPPER_CMAKE_FLAGS=",
            "EXT_FLAGS=-DCMAKE_CXX_COMPILER_LAUNCHER=",
            "WRAPPER_BUILD_DIR=wrapper-custom",
        )
        self.assertIn("-DCMAKE_CXX_COMPILER_LAUNCHER=sccache", engine)
        self.assertNotIn("-DCMAKE_CXX_COMPILER_LAUNCHER=sccache", wrapper)
        self.assertIn("-DCMAKE_CXX_COMPILER_LAUNCHER=", wrapper)
        self.assertIn(f"BUILD_DIR={self.root}/wrapper-custom", wrapper)


if __name__ == "__main__":
    unittest.main()
