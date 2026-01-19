from pathlib import Path

from lmgrep.repo_id import canonical_repo_root
from lmgrep.store import get_store_info


def test_store_dirs_differ(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    repo_a.mkdir()
    repo_b.mkdir()
    info_a = get_store_info(canonical_repo_root(repo_a))
    info_b = get_store_info(canonical_repo_root(repo_b))
    assert info_a.store_dir != info_b.store_dir
