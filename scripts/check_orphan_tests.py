#!/usr/bin/env python3
# Copyright 2026, Sirius Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file at the repo root for the full text.
"""Pre-commit guard against orphaned test files.

A ``test_*.cpp`` that exists under ``test/cpp`` but is not listed in
the CMake source inventories never compiles, so its coverage silently
vanishes. This check fails when such a file exists, unless it carries an
explicit, reasoned entry in ``test/cpp/orphan_test_allowlist.txt``.

Runs from the repo root (pre-commit's default cwd). No third-party deps.
"""

from __future__ import annotations

import pathlib
import re
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TEST_DIR = REPO_ROOT / "test" / "cpp"
CMAKE_INPUTS = [
    REPO_ROOT / "CMakeLists.txt",
    *sorted((REPO_ROOT / "cmake").glob("sirius-*.cmake")),
]
ALLOWLIST = TEST_DIR / "orphan_test_allowlist.txt"

# Matches any test/cpp/.../test_*.cpp reference in the CMake source inventories, including
# entries inside option-gated blocks (a gated test is not an orphan when its
# option is off).
CMAKE_TEST_REF = re.compile(r"test/cpp/[A-Za-z0-9_/]*test_[A-Za-z0-9_]+\.cpp")
CMAKE_BRACKET_OPEN = re.compile(r"\[(=*)\[")


def mask_cmake_comments(text: str) -> str:
    """Replace comments with whitespace, preserving literal arguments and boundaries.

    This is only a lexical scan: conditional references still count, and strings
    are not evaluated to decide whether they become a target's source files.
    """
    masked = list(text)
    index = 0
    quoted = False
    argument_start = True
    while index < len(text):
        char = text[index]
        if char == "\\":
            # An escaped quote/hash is literal; pairs of backslashes also matter.
            index += 2
            argument_start = False
            continue
        if char == '"':
            quoted = not quoted
            argument_start = False
            index += 1
            continue
        if quoted:
            index += 1
            continue

        comment = char == "#"
        bracket = (
            CMAKE_BRACKET_OPEN.match(text, index + 1 if comment else index)
            if comment or argument_start
            else None
        )
        if bracket:
            closing = "]" + bracket.group(1) + "]"
            end = text.find(closing, bracket.end())
            end = len(text) if end == -1 else end + len(closing)
        elif comment:
            end = text.find("\n", index)
            end = len(text) if end == -1 else end
        else:
            argument_start = char in " \t\r\n()"
            index += 1
            continue

        if comment:
            # Do not join path fragments on either side of a bracket comment.
            masked[index:end] = ["\n" if c == "\n" else " " for c in text[index:end]]
        # Bracket arguments are literal, including quotes, backslashes and '#'.
        argument_start = comment
        index = end
    return "".join(masked)


def read_allowlist() -> set[str]:
    entries: set[str] = set()
    if not ALLOWLIST.exists():
        return entries
    for raw in ALLOWLIST.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            entries.add(line)
    return entries


def main() -> int:
    tree_tests = {
        p.relative_to(REPO_ROOT).as_posix() for p in TEST_DIR.rglob("test_*.cpp")
    }
    cmake_tests = {
        test
        for path in CMAKE_INPUTS
        for test in CMAKE_TEST_REF.findall(mask_cmake_comments(path.read_text()))
    }
    allowlist = read_allowlist()

    orphans = sorted(tree_tests - cmake_tests - allowlist)
    stale_allowlist = sorted(allowlist - tree_tests)

    status = 0
    if orphans:
        status = 1
        print("Orphaned test file(s) — present in the tree but not in TEST_SOURCES,")
        print("so they never compile and their coverage silently vanishes:")
        for path in orphans:
            print(f"  {path}")
        print(
            "Add them to the CMake test source inventory (or, with a reason, to "
            "test/cpp/orphan_test_allowlist.txt)."
        )
    if stale_allowlist:
        status = 1
        print("Stale allowlist entr(y/ies) — listed but no longer in the tree:")
        for path in stale_allowlist:
            print(f"  {path}")
        print("Remove them from test/cpp/orphan_test_allowlist.txt.")
    return status


if __name__ == "__main__":
    sys.exit(main())
