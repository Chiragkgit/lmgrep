from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from lmgrep.config import Config


@dataclass(frozen=True)
class ChunkData:
    start_line: int
    end_line: int
    text: str


LANGUAGE_BY_EXT = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".cs": "c_sharp",
}

DEFINITION_NODES = {
    "python": {"function_definition", "class_definition"},
    "javascript": {"function_declaration", "class_declaration"},
    "typescript": {"function_declaration", "class_declaration", "interface_declaration"},
    "tsx": {"function_declaration", "class_declaration", "interface_declaration"},
    "go": {"function_declaration", "method_declaration", "type_declaration"},
    "rust": {"function_item", "struct_item", "enum_item", "impl_item", "trait_item"},
    "java": {"class_declaration", "method_declaration", "interface_declaration", "enum_declaration"},
    "c": {"function_definition"},
    "cpp": {"function_definition", "class_specifier", "struct_specifier"},
    "c_sharp": {"class_declaration", "method_declaration", "interface_declaration", "struct_declaration"},
}

TEXT_EXTENSIONS = {
    ".md",
    ".markdown",
    ".mdx",
    ".txt",
    ".rst",
    ".log",
}

MAX_TEXT_CHARS = 4000
TEXT_OVERLAP_CHARS = 300


def chunk_file(path: Path, text: str, config: Config) -> list[ChunkData]:
    ext = path.suffix.lower()
    if ext in TEXT_EXTENSIONS:
        return chunk_text(text)
    language = LANGUAGE_BY_EXT.get(ext)
    if language:
        chunks = chunk_code_with_treesitter(text, language)
        if chunks:
            return chunks
    return chunk_by_lines(text, config.chunk_window_lines, config.chunk_overlap_lines)


def chunk_code_with_treesitter(text: str, language: str) -> list[ChunkData]:
    try:
        from tree_sitter_languages import get_parser
    except Exception:
        return []
    try:
        parser = get_parser(language)
    except Exception:
        return []
    if not parser:
        return []
    text_bytes = text.encode("utf-8", errors="replace")
    tree = parser.parse(text_bytes)
    root = tree.root_node
    target_types = DEFINITION_NODES.get(language, set())
    chunks: list[ChunkData] = []
    for node in root.children:
        if not node.is_named:
            continue
        if node.type not in target_types:
            continue
        start_line = node.start_point[0] + 1
        end_line = node.end_point[0] + 1
        snippet = text_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")
        if snippet.strip():
            chunks.append(ChunkData(start_line=start_line, end_line=end_line, text=snippet))
    return chunks


def chunk_by_lines(text: str, window_lines: int, overlap_lines: int) -> list[ChunkData]:
    lines = text.splitlines(keepends=True)
    if not lines:
        return []
    chunks: list[ChunkData] = []
    start = 0
    total = len(lines)
    while start < total:
        end = min(start + window_lines, total)
        chunk_text = "".join(lines[start:end])
        chunks.append(ChunkData(start_line=start + 1, end_line=end, text=chunk_text))
        if end >= total:
            break
        start = max(0, end - overlap_lines)
    return chunks


def _segments_from_text(text: str) -> list[tuple[int, int, str]]:
    lines = text.splitlines()
    segments: list[tuple[int, int, str]] = []
    current: list[str] = []
    start_line = 1
    for idx, line in enumerate(lines, start=1):
        if line.strip().startswith("#") and current:
            segments.append((start_line, idx - 1, "\n".join(current)))
            current = [line]
            start_line = idx
            continue
        if not line.strip():
            if current:
                segments.append((start_line, idx - 1, "\n".join(current)))
                current = []
            start_line = idx + 1
            continue
        if not current:
            start_line = idx
        current.append(line)
    if current:
        segments.append((start_line, len(lines), "\n".join(current)))
    return segments


def chunk_text(text: str) -> list[ChunkData]:
    segments = _segments_from_text(text)
    if not segments:
        return []
    chunks: list[ChunkData] = []
    i = 0
    while i < len(segments):
        start_i = i
        char_count = 0
        buffer: list[str] = []
        start_line = segments[i][0]
        end_line = segments[i][1]
        while i < len(segments):
            seg_text = segments[i][2]
            if buffer and char_count + len(seg_text) > MAX_TEXT_CHARS:
                break
            buffer.append(seg_text)
            char_count += len(seg_text)
            end_line = segments[i][1]
            i += 1
        chunks.append(ChunkData(start_line=start_line, end_line=end_line, text="\n\n".join(buffer)))
        if i >= len(segments):
            break
        overlap_len = 0
        j = i - 1
        while j >= start_i and overlap_len < TEXT_OVERLAP_CHARS:
            overlap_len += len(segments[j][2])
            j -= 1
        next_i = max(j + 1, start_i + 1)
        i = next_i
    return chunks
