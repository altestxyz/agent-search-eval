from ase import chunking, retrieval

COUNT = len


def test_a_hash_sign_inside_a_code_fence_is_not_a_heading():
    text = "# Build\n\nintro\n\n```sh\n# not a heading\nmake\n\nmake test\n```\n\n## Run\n\ngo"
    sections = chunking.split_sections(text)
    assert [heading for heading, _ in sections] == ["Build", "Build > Run"]
    assert any("# not a heading" in block and "make test" in block for block in sections[0][1])


def test_passages_respect_the_limit_and_keep_all_words():
    text = "# T\n\n" + "\n\n".join(" ".join(f"w{i}_{j}" for j in range(20)) for i in range(6)) + "\n\n" + "x" * 500
    chunks = chunking.chunk_document("v1:r/a.md", "v1", text, 120, COUNT)
    assert all(COUNT(c.text) <= 120 for c in chunks)
    assert [c.id for c in chunks] == [f"v1:r/a.md#{i:03d}" for i in range(len(chunks))]
    joined = "".join("".join(c.text.split()) for c in chunks)
    assert joined == "".join(text.split())


def test_a_header_file_is_not_read_as_markdown():
    chunks = chunking.chunk_document("v1:r/a.h", "v1", "# define X 1\n```\nint x;", 100, COUNT)
    assert chunks[0].heading == ""


def _index(**kwargs):
    docs = [("a", "set the context size with --ctx-size"), ("b", "build with cmake"), ("c", "the server port")]
    chunks = [chunking.Chunk(f"d#{i}", name, "v1", "", text) for i, (name, text) in enumerate(docs)]
    return retrieval.BM25Index(chunks, kwargs.get("k1", 1.2), 0.75)


def test_search_ranks_the_matching_passage_first_and_drops_non_matches():
    index = _index()
    assert index.search("ctx size", 3)[0][0] == "d#0"
    assert index.search("zzz", 3) == []
    assert index.hash() != _index(k1=1.5).hash()


def test_compound_terms_also_match_their_parts():
    assert set(retrieval.terms("--ctx-size llama_decode")) == {"ctx-size", "ctx", "size", "llama_decode", "llama", "decode"}


def test_evidence_takes_turns_between_searches_without_repeats():
    assert retrieval.merge_evidence([["a", "b", "c"], ["a", "d", "e"]], 4) == ["a", "b", "d", "c"]
    assert retrieval.merge_evidence([["a", "b", "c"]], 2) == ["a", "b"]
    assert retrieval.merge_evidence([[], []], 3) == []


def test_score_statistics():
    results = [("a", 4.0), ("b", 1.0)]
    assert retrieval.score_statistic(results, "top1", "q w") == 4.0
    assert retrieval.score_statistic(results, "mean_topk", "q w") == 2.5
    assert retrieval.score_statistic(results, "margin", "q w") == 3.0
    assert retrieval.score_statistic(results, "top1_per_term", "q w") == 2.0
    assert retrieval.score_statistic([], "top1", "q") == 0.0
