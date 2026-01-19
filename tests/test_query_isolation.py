from pathlib import Path

from lmgrep.indexer import index_repo
from lmgrep.search import query_repo


def test_query_does_not_cross_repo(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    config_dir = tmp_path / ".lmgrep"
    config_dir.mkdir()
    (config_dir / "config.yaml").write_text("embedding_model_name: __test__\n", encoding="utf-8")

    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    repo_a.mkdir()
    repo_b.mkdir()

    (repo_a / "alpha.txt").write_text("alpha unique content", encoding="utf-8")
    (repo_b / "beta.txt").write_text("beta unique content", encoding="utf-8")

    index_repo(repo_a)
    index_repo(repo_b)

    results = query_repo(repo_a, "alpha", topk=5)
    assert results
    assert all("alpha.txt" in result.path for result in results)
    assert all("beta.txt" not in result.path for result in results)
