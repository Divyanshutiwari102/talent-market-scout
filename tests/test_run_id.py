"""Fix #3: every run gets a unique run_id; outputs/ is ignored in git."""

import re
from pathlib import Path

import src.scout.main as main


RUN_ID_RE = re.compile(r"^scout-\d{8}T\d{6}-[0-9a-f]{6}$")


def test_make_run_id_is_unique_per_run():
    ids = {main.make_run_id() for _ in range(100)}
    assert len(ids) == 100, "run_ids must be unique across runs"
    for rid in ids:
        assert RUN_ID_RE.fullmatch(rid), f"unexpected run_id format: {rid}"


def test_outputs_directory_is_gitignored():
    gitignore = Path(__file__).resolve().parents[1] / ".gitignore"
    assert "outputs/" in gitignore.read_text()
