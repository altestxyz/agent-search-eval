"""Fetch pinned sources, measure them, and build the corpus snapshot.

The corpus text stays under data/, which git ignores. Nothing from a fetched
repository is executed.
"""

from __future__ import annotations

import fnmatch
import pathlib
import subprocess
import urllib.request
from dataclasses import dataclass

from ase import chunking, files, tokens

SPEC_PATH = "config/corpus.json"
MANIFEST_PATH = "data/corpus_manifest.json"
CORPUS_DIR = "data/corpus"
MEASURE_PATH = "data/measure.csv"
MEASURE_SUFFIXES = (".md", ".txt", ".h")


@dataclass(frozen=True)
class Document:
    id: str
    version: str
    text: str


def load_spec(root):
    return files.read_json(pathlib.Path(root) / SPEC_PATH)


def source_dir(root, source):
    return pathlib.Path(root) / "data" / "sources" / f"{source['name']}-{source['version']}"


def _git(*args):
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout.strip()


def fetch_source(root, source):
    """Clone one tag and refuse it unless its commit is the pinned one."""
    if not source.get("tag"):
        raise ValueError(f"{source['name']} {source['version']}: no tag chosen yet in {SPEC_PATH}")
    dest = source_dir(root, source)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        _git("clone", "--depth", "1", "--branch", source["tag"], "--", source["repo"], str(dest))
    head = _git("-C", str(dest), "rev-parse", "HEAD")
    if not source.get("commit"):
        raise ValueError(f"{source['name']} {source['tag']} is at commit {head}. Check it, then pin it in {SPEC_PATH}")
    if head != source["commit"]:
        raise ValueError(f"{source['name']} {source['tag']}: commit {head} is not the pinned {source['commit']}")
    if _git("-C", str(dest), "status", "--porcelain"):
        raise ValueError(f"{dest} has local changes")
    return head


def fetch_tokenizer(root, spec):
    dest = pathlib.Path(root) / tokens.TOKENIZER_PATH
    if dest.exists():
        return dest
    info = spec["tokenizer"]
    url = f"https://huggingface.co/{info['repo']}/resolve/{info['revision']}/{info['file']}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as response:
        dest.write_bytes(response.read())
    return dest


def _repo_files(directory):
    """Regular files inside the clone. Symbolic links are skipped."""
    base = pathlib.Path(directory).resolve()
    out = []
    for path in sorted(base.rglob("*")):
        relative = path.relative_to(base)
        if ".git" in relative.parts or path.is_symlink() or not path.is_file():
            continue
        if not path.resolve().is_relative_to(base):
            continue
        out.append((relative.as_posix(), path))
    return out


def _read_text(path):
    return path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")


def select_sections(text, wanted):
    """Keep only the named Markdown sections, each under one heading that holds its full trail.

    A trail is the section's headings joined by " > ". Subsections are kept only if named too.
    Headings inside code blocks do not count.
    """
    found = {}
    trail = []
    current = None
    fence = None
    for line in text.split("\n"):
        mark = chunking.FENCE.match(line)
        heading = None if fence or mark else chunking.HEADING.match(line)
        if mark:
            fence = None if fence == mark.group(1) else fence or mark.group(1)
        if heading:
            level = len(heading.group(1))
            trail = [item for item in trail if item[0] < level] + [(level, heading.group(2))]
            name = " > ".join(title for _, title in trail)
            current = None
            if name in wanted:
                if name in found:
                    raise ValueError(f"section appears twice: {name!r}")
                current = found[name] = [f"## {name}"]
        elif current is not None:
            current.append(line)
    missing = [name for name in wanted if name not in found]
    if missing:
        raise ValueError(f"no section {missing[0]!r}")
    return "\n\n".join("\n".join(lines).strip() for lines in found.values()) + "\n"


def measure(root, spec, counter):
    """Token counts of every candidate file, for choosing the subset at checkpoint 3."""
    rows = []
    for source in spec["sources"]:
        directory = source_dir(root, source)
        if not directory.exists():
            continue
        for relative, path in _repo_files(directory):
            if relative.lower().endswith(MEASURE_SUFFIXES):
                rows.append(
                    {
                        "version": source["version"],
                        "source": source["name"],
                        "path": relative,
                        "tokens": counter.count(_read_text(path)),
                        "counter": counter.name,
                    }
                )
    return rows


def render_passage(passage_id, text):
    """Every passage names its document and version, in every strategy that sees documents."""
    version, _, rest = passage_id.partition(":")
    document = rest.partition("#")[0]
    return f"[{passage_id}] (document: {document}, version: {version})\n{text.strip()}"


def stuffed_text(documents):
    return "\n\n".join(render_passage(doc.id, doc.text) for doc in documents)


def build(root, spec, counter, allow_over=False):
    root = pathlib.Path(root)
    documents = []
    for source in spec["sources"]:
        if not source.get("include"):
            raise ValueError(f"{source['name']} {source['version']}: the include list is empty (checkpoint 3)")
        fetch_source(root, source)
        available = _repo_files(source_dir(root, source))
        chosen = {}
        for pattern in source["include"]:
            matched = [(rel, path) for rel, path in available if fnmatch.fnmatchcase(rel, pattern)]
            if not matched:
                raise ValueError(f"{source['name']} {source['version']}: nothing matches {pattern!r}")
            chosen.update(matched)
        sections = source.get("sections", {})
        unused = sorted(set(sections) - set(chosen))
        if unused:
            raise ValueError(f"{source['name']} {source['version']}: sections given for a file that is not included: {unused[0]}")
        for relative in sorted(chosen):
            doc_id = f"{source['version']}:{source['name']}/{relative}"
            text = _read_text(chosen[relative])
            if relative in sections:
                try:
                    text = select_sections(text, sections[relative])
                except ValueError as error:
                    raise ValueError(f"{doc_id}: {error}") from None
            documents.append((source, relative, Document(doc_id, source["version"], text)))

    total = counter.count(stuffed_text([doc for _, _, doc in documents]))
    ceiling = spec["token_ceiling"]
    if total > ceiling and not allow_over:
        raise ValueError(f"corpus is {total} tokens ({counter.name}), above the ceiling of {ceiling}")

    entries = []
    for source, relative, doc in documents:
        local = pathlib.Path(CORPUS_DIR) / doc.version / source["name"] / relative
        files.write_text(root / local, doc.text)
        entries.append(
            {
                "id": doc.id,
                "version": doc.version,
                "file": local.as_posix(),
                "sha256": files.sha256_file(root / local),
                "tokens": counter.count(doc.text),
            }
        )
    manifest = {
        "documents": entries,
        "total_tokens": total,
        "token_counter": counter.name,
        "tokenizer_sha256": counter.sha256,
        "token_ceiling": ceiling,
        "sources": [{k: s.get(k) for k in ("name", "version", "repo", "tag", "commit")} for s in spec["sources"]],
        "corpus_hash": files.hash_object([[e["id"], e["sha256"]] for e in entries]),
    }
    files.write_json(root / MANIFEST_PATH, manifest)
    return manifest


def load_documents(root):
    """Read the built snapshot and check every file against the manifest."""
    root = pathlib.Path(root)
    manifest = files.read_json(root / MANIFEST_PATH)
    documents = []
    for entry in manifest["documents"]:
        path = root / entry["file"]
        if files.sha256_file(path) != entry["sha256"]:
            raise ValueError(f"{entry['file']} differs from the corpus manifest: rebuild the corpus")
        documents.append(Document(entry["id"], entry["version"], path.read_text(encoding="utf-8")))
    if files.hash_object([[e["id"], e["sha256"]] for e in manifest["documents"]]) != manifest["corpus_hash"]:
        raise ValueError("corpus manifest hash does not match its documents")
    return manifest, documents
