from pathlib import Path

from lmgrep.repo_id import canonical_repo_root, compute_repo_id


def test_repo_id_stable(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    path_a = repo
    path_b = repo / ".." / "repo"
    root_a = canonical_repo_root(path_a)
    root_b = canonical_repo_root(path_b)
    assert compute_repo_id(root_a) == compute_repo_id(root_b)
