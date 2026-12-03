# Copyright 2026, Sirius Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file at the repo root for the full text.
"""CPU-only regressions for the orphan guard, using isolated source inventories."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import pathlib
import tempfile
import unittest
from unittest import mock

SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "scripts/check_orphan_tests.py"
SPEC = importlib.util.spec_from_file_location("check_orphan_tests", SCRIPT)
guard = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(guard)


class OrphanTestsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = pathlib.Path(temporary.name)
        self.test_dir = self.root / "test/cpp"
        self.test_dir.mkdir(parents=True)
        self.cmake = self.root / "CMakeLists.txt"
        self.cmake.write_text("")
        self.module = self.root / "cmake/sirius-tests.cmake"
        self.module.parent.mkdir()
        self.module.write_text("")
        self.allowlist = self.test_dir / "orphan_test_allowlist.txt"
        patcher = mock.patch.multiple(
            guard,
            REPO_ROOT=self.root,
            TEST_DIR=self.test_dir,
            CMAKE_INPUTS=[self.cmake, self.module],
            ALLOWLIST=self.allowlist,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def add_test(self, name="test_example.cpp"):
        path = self.test_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("// Fixture only; no compiler required.\n")
        return path.relative_to(self.root).as_posix()

    def run_guard(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = guard.main()
        return status, output.getvalue()

    def assert_orphan(self, reference):
        status, output = self.run_guard()
        self.assertEqual(status, 1)
        self.assertIn("Orphaned test file(s)", output)
        self.assertIn(f"  {reference}\n", output)

    def test_active_references_in_root_and_split_module(self):
        first = self.add_test("test_root.cpp")
        second = self.add_test("nested/test_module.cpp")
        self.cmake.write_text(f"set(TEST_SOURCES {first} {first})\n")
        self.module.write_text(f"list(APPEND TEST_SOURCES {second})\n")
        self.assertEqual(self.run_guard(), (0, ""))

    def test_comment_only_references_are_orphans(self):
        reference = self.add_test()
        comments = [
            f"# {reference}",
            f"# {reference}\nset(TEST_SOURCES)\n",
            f"#[[\n{reference}\n]]\n",
            f"#[=[\n{reference}\n]=]\n",
            f"#[==[ ]] ]=] {reference} ]==]\n",
            f"#[=[ unterminated {reference}\n",
        ]
        for comment in comments:
            with self.subTest(comment=comment):
                self.cmake.write_text(comment)
                self.assert_orphan(reference)

    def test_backslash_does_not_extend_line_comment(self):
        reference = self.add_test()
        self.cmake.write_text(f"set(TEST_SOURCES # \\\n{reference}\n)\n")
        self.assertEqual(self.run_guard(), (0, ""))

    def test_comment_quotes_and_backslashes_do_not_change_lexing(self):
        hidden = self.add_test("test_hidden.cpp")
        active = self.add_test("test_active.cpp")
        self.cmake.write_text(
            f'# " \\ {hidden}\nset(TEST_SOURCES {active})\n' f'#[=[ " \\ {hidden} ]=]\n'
        )
        status, output = self.run_guard()
        self.assertEqual(status, 1)
        self.assertIn(f"  {hidden}\n", output)
        self.assertNotIn(f"  {active}\n", output)

    def test_inline_comments_keep_active_references_on_both_sides(self):
        first = self.add_test("test_first.cpp")
        second = self.add_test("test_second.cpp")
        hidden = self.add_test("test_hidden.cpp")
        self.cmake.write_text(
            f"set(TEST_SOURCES {first}#[=[ {hidden} ]=]{second} # trailing\n)\n"
        )
        status, output = self.run_guard()
        self.assertEqual(status, 1)
        self.assertIn(f"  {hidden}\n", output)
        self.assertNotIn(f"  {first}\n", output)
        self.assertNotIn(f"  {second}\n", output)

    def test_comment_masking_does_not_join_path_fragments(self):
        reference = self.add_test()
        self.cmake.write_text("set(TEST_SOURCES test/cpp/#[[ gap ]]test_example.cpp)\n")
        self.assert_orphan(reference)

    def test_hashes_in_quoted_and_bracket_arguments_are_literal(self):
        reference = self.add_test()
        arguments = [
            f'"# {reference}"',
            f'"#[=[ {reference} ]=]"',
            f'"escaped \\" # {reference}"',
            f"[[# {reference}]]",
            f'[=[ ]] # \\" {reference} ]=]',
            f"[==[ ]=] # {reference} ]==]",
        ]
        for argument in arguments:
            with self.subTest(argument=argument):
                self.cmake.write_text(f"set(TEST_SOURCES {argument})\n")
                self.assertEqual(self.run_guard(), (0, ""))

    def test_comments_resume_after_literal_arguments(self):
        reference = self.add_test()
        for literal in ['"# literal"', "[[# literal]]", "[=[# literal]=]"]:
            with self.subTest(literal=literal):
                self.cmake.write_text(f"set(TEST_SOURCES {literal} # {reference}\n)\n")
                self.assert_orphan(reference)

    def test_escaped_hash_and_backslash_parity(self):
        reference = self.add_test()
        for count in (1, 2, 3, 4):
            with self.subTest(backslashes=count):
                escapes = "\\" * count
                self.cmake.write_text(
                    f"set(TEST_SOURCES prefix{escapes}# {reference}\n)\n"
                )
                if count % 2:
                    self.assertEqual(self.run_guard(), (0, ""))
                else:
                    self.assert_orphan(reference)

    def test_bracket_open_inside_unquoted_token_is_not_an_argument(self):
        reference = self.add_test()
        for prefix in ("prefix", "prefix\\ ", "\\[", "prefix;"):
            with self.subTest(prefix=prefix):
                self.cmake.write_text(
                    f"set(TEST_SOURCES {prefix}[[# {reference}\n]])\n"
                )
                self.assert_orphan(reference)

    def test_conditional_and_separate_target_references_count(self):
        optional = self.add_test("test_optional.cpp")
        linux = self.add_test("test_linux.cpp")
        separate = self.add_test("test_separate.cpp")
        self.module.write_text(
            f"if(OFF)\nlist(APPEND TEST_SOURCES {optional})\nendif()\n"
            f'if(CMAKE_SYSTEM_NAME STREQUAL "Linux")\n'
            f"add_executable(fault_test {linux})\nendif()\n"
            f"add_library(api_test OBJECT {separate})\n"
        )
        self.assertEqual(self.run_guard(), (0, ""))

    def test_reasoned_allowlist_and_redundant_existing_entry(self):
        reference = self.add_test()
        self.allowlist.write_text(
            f"# Intentional exemptions\n\n{reference} # external target\n"
        )
        self.assertEqual(self.run_guard(), (0, ""))
        self.cmake.write_text(f"set(TEST_SOURCES {reference})\n")
        self.assertEqual(self.run_guard(), (0, ""))

    def test_orphan_and_stale_diagnostics_are_sorted(self):
        second = self.add_test("test_z.cpp")
        first = self.add_test("test_a.cpp")
        self.allowlist.write_text(
            "test/cpp/test_stale_z.cpp\ntest/cpp/test_stale_a.cpp\n"
        )
        status, output = self.run_guard()
        self.assertEqual(status, 1)
        self.assertIn("Orphaned test file(s)", output)
        self.assertIn("Stale allowlist entr(y/ies)", output)
        entries = [
            line.strip() for line in output.splitlines() if line.startswith("  ")
        ]
        self.assertEqual(
            entries,
            [first, second, "test/cpp/test_stale_a.cpp", "test/cpp/test_stale_z.cpp"],
        )

    def test_stale_allowlist_alone_fails(self):
        self.allowlist.write_text("test/cpp/test_removed.cpp # removed\n")
        status, output = self.run_guard()
        self.assertEqual(status, 1)
        self.assertIn("Stale allowlist entr(y/ies)", output)
        self.assertNotIn("Orphaned test file(s)", output)

    def test_missing_cmake_input_propagates_error(self):
        self.module.unlink()
        with self.assertRaises(FileNotFoundError):
            self.run_guard()

    def test_unreadable_inventory_or_allowlist_propagates_error(self):
        self.allowlist.write_text("")
        read_text = pathlib.Path.read_text
        for unreadable in (self.cmake, self.module, self.allowlist):
            with self.subTest(unreadable=unreadable):

                def read(path, *args, **kwargs):
                    if path == unreadable:
                        raise PermissionError("fixture read denied")
                    return read_text(path, *args, **kwargs)

                with mock.patch.object(
                    pathlib.Path, "read_text", autospec=True, side_effect=read
                ):
                    with self.assertRaises(PermissionError):
                        self.run_guard()


if __name__ == "__main__":
    unittest.main()
