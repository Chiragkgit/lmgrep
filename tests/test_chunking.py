from pathlib import Path

import pytest

from lmgrep.chunking import chunk_file
from lmgrep.config import Config


def test_chunking_line_ranges(tmp_path: Path) -> None:
    pytest.importorskip("tree_sitter_languages")
    sample = """def foo():\n    return 1\n\nclass Bar:\n    def baz(self):\n        return 2\n"""
    path = tmp_path / "sample.py"
    path.write_text(sample, encoding="utf-8")
    chunks = chunk_file(path, sample, Config())
    assert len(chunks) >= 2
    assert chunks[0].start_line == 1
    assert chunks[0].end_line >= 2
    assert chunks[1].start_line == 4
    assert chunks[1].end_line >= 6
