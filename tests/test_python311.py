"""The program promises Python 3.11 (pyproject.toml), but it is written on a newer one. Python 3.12 accepts f-strings
that 3.11 rejects as a syntax error: a quote reused inside {...}, a backslash or a comment there. One such line stops
the whole package from importing on 3.11, so this test finds them on the newer Python."""

from __future__ import annotations

import sys
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def newer_only_fstrings(path: Path) -> list[str]:
    found: list[str] = []
    open_strings: list[str] = []                      # the quotes of the f-strings we are inside of
    with tokenize.open(path) as handle:
        for token in tokenize.generate_tokens(handle.readline):
            kind = tokenize.tok_name[token.type]
            where = f"{path.relative_to(ROOT)}:{token.start[0]}"
            if kind == "FSTRING_START":
                quote = token.string.lstrip("rRfFbBuU")
                if open_strings and quote[0] == open_strings[-1][0] and len(quote) <= len(open_strings[-1]):
                    found.append(f"{where}: an f-string inside an f-string reuses its quote")
                open_strings.append(quote)
            elif kind == "FSTRING_END":
                open_strings.pop()
            elif open_strings and kind == "STRING":
                quote = token.string.lstrip("rRbBuU")
                if quote[0] == open_strings[-1][0] and len(open_strings[-1]) == 1:
                    found.append(f"{where}: {token.string[:30]} reuses the quote of the f-string around it")
                if "\\" in token.string:
                    found.append(f"{where}: a backslash inside the braces of an f-string")
            elif open_strings and kind == "COMMENT":
                found.append(f"{where}: a comment inside the braces of an f-string")
    return found


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Python 3.11 reports these itself, as a syntax error on import")
def test_no_f_string_that_only_python_312_accepts():
    files = [p for folder in ("src", "tests", "tools", "publish/overlay/tools") for p in (ROOT / folder).rglob("*.py")]
    files += list((ROOT / "publish").glob("*.py"))
    assert files
    found = [line for path in files for line in newer_only_fstrings(path)]
    assert not found, "\n".join(found)
