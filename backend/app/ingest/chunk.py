"""Turn one Markdown / MDX page into retrieval chunks.

Rules:
* Front matter gives the page title. JSX-only lines and import statements are dropped.
* The page is split at headings, so a chunk never mixes two sections.
* A section longer than ``max_chars`` is split at paragraph boundaries, with a
  short overlap. A fenced code block is never cut in the middle.
* Every chunk carries its heading path ("Page > H2 > H3"). The heading path is
  embedded together with the text, because a section body often does not repeat
  the name of the thing it describes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import yaml

FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.S)
HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")
IMPORT = re.compile(r"^\s*(import|export)\s.+$")
JSX_TAG_ONLY = re.compile(r"^\s*</?[A-Za-z][\w.]*(\s[^>]*)?/?>\s*$")
JSX_ATTR = re.compile(r"<([A-Z]\w*)\s+([^>]*?)/?>")
TITLE_ATTR = re.compile(r'(?:title|name|path|query|body)="([^"]+)"')
TYPE_ATTR = re.compile(r'type="([^"]+)"')


@dataclass(frozen=True)
class Chunk:
    ordinal: int
    heading: str
    content: str

    @property
    def text_for_embedding(self) -> str:
        return f"{self.heading}\n\n{self.content}"


def parse_front_matter(raw: str) -> tuple[dict, str]:
    match = FRONT_MATTER.match(raw)
    if not match:
        return {}, raw
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError:
        meta = {}
    return (meta if isinstance(meta, dict) else {}), raw[match.end() :]


def clean_mdx(body: str) -> str:
    """Drop MDX syntax that carries no meaning; keep the text of components that do."""
    out: list[str] = []
    in_fence = False
    for line in body.splitlines():
        if FENCE.match(line):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence:
            out.append(line)
            continue
        if IMPORT.match(line):
            continue
        # <ParamField path="sample_rate" type="int"> -> "sample_rate (int)"
        tag = JSX_ATTR.search(line)
        if tag and JSX_TAG_ONLY.match(line):
            name = TITLE_ATTR.search(tag.group(2))
            if name:
                kind = TYPE_ATTR.search(tag.group(2))
                out.append(f"**{name.group(1)}**" + (f" ({kind.group(1)})" if kind else ""))
            continue
        if JSX_TAG_ONLY.match(line):
            continue
        out.append(line)
    text = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _sections(title: str, body: str) -> list[tuple[str, str]]:
    """Split at headings. Returns (heading path, text) pairs."""
    path: list[tuple[int, str]] = []
    sections: list[tuple[str, list[str]]] = [(title, [])]
    in_fence = False
    for line in body.splitlines():
        if FENCE.match(line):
            in_fence = not in_fence
        match = None if in_fence else HEADING.match(line)
        if match:
            level, text = len(match.group(1)), match.group(2).strip("# ").strip()
            path = [(lv, t) for lv, t in path if lv < level] + [(level, text)]
            sections.append((" > ".join([title] + [t for _, t in path]), []))
        else:
            sections[-1][1].append(line)
    return [(h, "\n".join(lines).strip()) for h, lines in sections if "\n".join(lines).strip()]


def _blocks(text: str) -> list[str]:
    """Paragraphs, with each fenced code block kept as one block."""
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if FENCE.match(line):
            in_fence = not in_fence
        if not line.strip() and not in_fence:
            if current:
                blocks.append("\n".join(current))
                current = []
        else:
            current.append(line)
    if current:
        blocks.append("\n".join(current))
    return blocks


def _split_oversized(blocks: list[str], limit: int) -> list[str]:
    """Cut a block that is far over the limit (a very long code sample or table) at line breaks."""
    out: list[str] = []
    for block in blocks:
        if len(block) <= limit:
            out.append(block)
            continue
        part: list[str] = []
        size = 0
        for line in block.splitlines():
            if part and size + len(line) > limit:
                out.append("\n".join(part))
                part, size = [], 0
            part.append(line[:limit])
            size += len(line) + 1
        if part:
            out.append("\n".join(part))
    return out


def _pack(blocks: list[str], max_chars: int, overlap_chars: int) -> list[str]:
    pieces: list[str] = []
    current = ""
    for block in _split_oversized(blocks, max_chars * 2):
        if current and len(current) + len(block) + 2 > max_chars:
            pieces.append(current)
            tail = current[-overlap_chars:] if overlap_chars else ""
            # Start the overlap at a line break so it does not begin mid-sentence.
            tail = tail[tail.find("\n") + 1 :] if "\n" in tail else ""
            current = (tail + "\n\n" + block).strip() if tail else block
        else:
            current = (current + "\n\n" + block).strip() if current else block
    if current:
        pieces.append(current)
    return pieces


def chunk_page(
    raw: str, *, fallback_title: str, max_chars: int = 1600, overlap_chars: int = 200
) -> tuple[str, list[Chunk]]:
    """Return (page title, chunks) for one page."""
    meta, body = parse_front_matter(raw)
    title = str(meta.get("title") or fallback_title).strip()
    description = str(meta.get("description") or "").strip()
    body = clean_mdx(body)
    if description:
        body = f"{description}\n\n{body}"
    chunks: list[Chunk] = []
    for heading, text in _sections(title, body):
        for piece in _pack(_blocks(text), max_chars, overlap_chars):
            if len(piece) >= 40:  # skip stubs such as a lone link
                chunks.append(Chunk(ordinal=len(chunks), heading=heading, content=piece))
    return title, chunks
