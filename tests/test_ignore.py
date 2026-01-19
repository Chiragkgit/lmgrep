from pathlib import Path

from lmgrep.config import Config
from lmgrep.ignore import build_ignore_spec, should_ignore


def test_ignore_rules(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
    spec = build_ignore_spec(repo, Config())
    assert should_ignore(Path("node_modules/package.json"), spec, is_dir=False)
    assert should_ignore(Path("ignored.txt"), spec, is_dir=False)
    assert not should_ignore(Path("src/main.py"), spec, is_dir=False)
