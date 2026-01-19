# lmgrep

Local-only semantic grep for codebases. Index once per repo, then query semantically with line ranges and snippets.

## Quickstart

```bash
pipx install -e .

cd /path/to/repo
lmgrep index
lmgrep q "where is auth initialized?"
lmgrep watch
```

## CLI

- `lmgrep index`
- `lmgrep q "question"`
- `lmgrep watch`
- `lmgrep status`
- `lmgrep rebuild`
- `lmgrep clear`

## MCP server

Run the MCP server:

```bash
python -m lmgrep.mcp_server
```

Tool reference:

- `lmgrep_docs`: return MCP tool documentation and examples.
- `lmgrep_index`: index a repo and build the vector store.
- `lmgrep_query`: run a semantic query against an indexed repo.
- `lmgrep_status`: get index status and store metadata.
- `lmgrep_rebuild`: rebuild the index for a repo.
- `lmgrep_clear`: delete the index store for a repo.

Example tool calls:

```json
{"tool": "lmgrep_docs", "args": {}}
```

```json
{"tool": "lmgrep_index", "args": {"repo_root": "/path/to/repo"}}
```

```json
{"tool": "lmgrep_query", "args": {"repo_root": "/path/to/repo", "query": "where is auth initialized?", "topk": 10}}
```

```json
{"tool": "lmgrep_status", "args": {"repo_root": "/path/to/repo"}}
```

```json
{"tool": "lmgrep_rebuild", "args": {"repo_root": "/path/to/repo"}}
```

```json
{"tool": "lmgrep_clear", "args": {"repo_root": "/path/to/repo"}}
```

## Config

Global config: `~/.lmgrep/config.yaml`
Per-store config: `~/.lmgrep/stores/<repo_id>/config.yaml`

Supported keys:

- `embedding_model_name`
- `max_file_size_mb`
- `include_extensions`
- `exclude_extensions`
- `use_rerank`
- `topk_default`
- `chunk_window_lines` 
- `chunk_overlap_lines` 
- `rebuild_stale_threshold`

## Notes

- Stores live under `~/.lmgrep/stores/<repo_id>` and never mix data between repos.
- To switch embedding models for a repo, clear or rebuild the store.
- Optional extras: `pipx install -e .[fast-hash,pdf]` for `xxhash` and PDF support.
- Python 3.11 or 3.12 is required (torch and tree-sitter do not support 3.13 yet).

## Dev venv

```bash
scripts/venv.sh
```
