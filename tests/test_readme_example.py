"""The README's code example runs and prints exactly the output shown under it."""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

from quant_pricing.studies.headline import headline_block

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()


def test_readme_example_prints_the_shown_output() -> None:
    block = README.split("<!-- EXAMPLE:START -->")[1].split("<!-- EXAMPLE:END -->")[0]
    code = re.search(r"```python\n(.*?)```", block, re.S)
    shown = re.search(r"<!-- EXAMPLE:END -->.*?```text\n(.*?)```", README, re.S)
    assert code and shown
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code.group(1), "README example", "exec"), {})
    assert out.getvalue() == shown.group(1)


def test_headline_table_matches_the_committed_results() -> None:
    current = README.split("<!-- HEADLINE:START -->")[1].split("<!-- HEADLINE:END -->")[0]
    assert current.strip() == headline_block(ROOT).strip()
