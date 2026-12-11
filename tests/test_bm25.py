"""Run: python -m pytest tests  (or: python tests/test_bm25.py)"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from investigator.retrieval.bm25 import BM25, tokenize  # noqa: E402

DOCS = [
    ("d1", "NVIDIA data center revenue grew strongly"),
    ("d2", "AMD revenue grew"),
    ("d3", "Intel announced a new CEO"),
]


def test_tokenize_keeps_numbers():
    assert tokenize("Revenue was $26.97 billion, up 2,345") == ["revenue", "26.97", "billion", "up", "2,345"]


def test_hand_computed_score():
    """Worked example you can also do on paper in the exam (k1=1.5, b=0.75)."""
    bm = BM25(k1=1.5, b=0.75)
    bm.add_many(DOCS)
    # N = 3, doc lengths 6, 3, 4 -> avgdl = 13/3 = 4.333
    # "nvidia" appears in 1 doc: idf = ln((3-1+0.5)/(1+0.5) + 1) = ln(2.6667) = 0.9808
    # d1: tf=1, |D|=6 -> norm = 1.5*(0.25 + 0.75*6/4.333) = 1.9327
    #     score = 0.9808 * 1*2.5 / (1 + 1.9327) = 0.8361
    idf = math.log((3 - 1 + 0.5) / (1 + 0.5) + 1)
    norm = 1.5 * (1 - 0.75 + 0.75 * 6 / (13 / 3))
    expected = idf * 2.5 / (1 + norm)
    (doc, score), = bm.search("NVIDIA", k=1)
    assert doc == "d1" and abs(score - expected) < 1e-9
    assert abs(expected - 0.8361) < 1e-3


def test_length_normalisation():
    """'revenue grew' occurs once in d1 and d2; the shorter d2 must rank first."""
    bm = BM25()
    bm.add_many(DOCS)
    assert [d for d, _ in bm.search("revenue grew")][:2] == ["d2", "d1"]


def test_incremental_add_matches_full_build():
    full = BM25(); full.add_many(DOCS + [("d4", "NVIDIA and AMD compete in GPUs")])
    inc = BM25(); inc.add_many(DOCS); inc.add("d4", "NVIDIA and AMD compete in GPUs")
    assert full.search("NVIDIA GPUs") == inc.search("NVIDIA GPUs")


def test_same_ranking_as_reference_library():
    """Sanity check against rank_bm25 (it uses a slightly different IDF, so compare rankings only)."""
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        return
    corpus = DOCS + [("d4", "NVIDIA and AMD compete in GPUs"), ("d5", "Apple revenue declined in China"),
                     ("d6", "Microsoft cloud revenue grew"), ("d7", "Intel foundry losses widened")]
    ours = BM25(); ours.add_many(corpus)
    ref = BM25Okapi([tokenize(t) for _, t in corpus], k1=1.5, b=0.75)
    q = "NVIDIA GPUs"
    ref_scores = ref.get_scores(tokenize(q))
    ref_top = corpus[max(range(len(corpus)), key=lambda i: ref_scores[i])][0]
    assert ours.search(q, k=1)[0][0] == ref_top


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
