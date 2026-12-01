"""Split documents into passages: by heading first, then by paragraph, up to a token limit."""

from __future__ import annotations

import re
from dataclasses import dataclass

HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    version: str
    heading: str
    text: str


def split_sections(text, markdown=True):
    """Return (heading trail, blocks). A block is a paragraph or a whole fenced code block."""
    sections = []
    trail = []
    blocks = []
    block = []
    fence = None

    def end_block():
        if block:
            blocks.append("\n".join(block))
            block.clear()

    def end_section():
        end_block()
        if blocks:
            sections.append((" > ".join(title for _, title in trail), list(blocks)))
            blocks.clear()

    for line in text.split("\n"):
        mark = FENCE.match(line) if markdown else None
        if fence:
            block.append(line)
            if mark and mark.group(1) == fence:
                fence = None
                end_block()
            continue
        if mark:
            end_block()
            fence = mark.group(1)
            block.append(line)
            continue
        heading = HEADING.match(line) if markdown else None
        if heading:
            end_section()
            level = len(heading.group(1))
            trail[:] = [item for item in trail if item[0] < level] + [(level, heading.group(2))]
            block.append(line)
            continue
        if line.strip():
            block.append(line.rstrip())
        else:
            end_block()
    end_section()
    return sections


def _split_long(block, max_tokens, count):
    """Break an oversized block by lines, and an oversized line by characters."""
    pieces = []
    for line in block.split("\n"):
        while count(line) > max_tokens:
            cut = max(1, len(line) * max_tokens // count(line))
            while cut > 1 and count(line[:cut]) > max_tokens:
                cut = cut * 9 // 10
            pieces.append(line[:cut])
            line = line[cut:]
        pieces.append(line)
    return pieces


def _pack(parts, max_tokens, count, joiner):
    packed = []
    current = []
    for part in parts:
        if current and count(joiner.join([*current, part])) > max_tokens:
            packed.append(joiner.join(current))
            current = []
        current.append(part)
    if current:
        packed.append(joiner.join(current))
    return packed


def chunk_document(doc_id, version, text, max_tokens, count):
    markdown = doc_id.lower().endswith(".md")
    chunks = []
    for heading, blocks in split_sections(text, markdown):
        parts = []
        for block in blocks:
            if count(block) > max_tokens:
                parts.extend(_pack(_split_long(block, max_tokens, count), max_tokens, count, "\n"))
            else:
                parts.append(block)
        for body in _pack(parts, max_tokens, count, "\n\n"):
            if body.strip():
                chunks.append(Chunk(f"{doc_id}#{len(chunks):03d}", doc_id, version, heading, body))
    return chunks


def chunk_corpus(documents, max_tokens, count):
    return [chunk for doc in documents for chunk in chunk_document(doc.id, doc.version, doc.text, max_tokens, count)]
