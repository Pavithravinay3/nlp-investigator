"""Run: python tests/test_reasoning.py  — unit tests for decomposition (D) and contradiction typing (E)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from investigator.reasoning.contradictions import find_conflicts  # noqa: E402
from investigator.reasoning.decompose import decompose  # noqa: E402
from investigator.reasoning.verify import _numbers_ok  # noqa: E402


def test_decompose_companies_and_years():
    subs = [s.text for s in decompose("Did NVIDIA or AMD grow revenue faster between fiscal 2024 and 2025?")]
    assert subs == ["Did NVIDIA grow revenue faster in fiscal 2024?", "Did NVIDIA grow revenue faster in fiscal 2025?",
                    "Did AMD grow revenue faster in fiscal 2024?", "Did AMD grow revenue faster in fiscal 2025?"]


def test_decompose_comparison_tail():
    assert [s.text for s in decompose("How did Apple's revenue change vs Microsoft?")] == \
        ["How did Microsoft revenue change?", "How did Apple's revenue change?"]


def test_decompose_clauses():
    assert len(decompose("Who supplies NVIDIA, and what was Intel revenue in 2026?")) == 2


def test_simple_question_not_split():
    assert len(decompose("What are the main risks?")) == 1


EV = [
    {"chunk_id": "a", "ticker": "NVDA", "form": "10-K", "report_date": "2025-01-26", "text": "Revenue for fiscal year 2025 was $130.5 billion."},
    {"chunk_id": "b", "ticker": "NVDA", "form": "10-Q", "report_date": "2025-04-27", "text": "Revenue for the quarter was $44.1 billion."},
    {"chunk_id": "c", "ticker": "NVDA", "form": "8-K", "report_date": "2025-02-26", "text": "Non-GAAP gross margin was 75.5%."},
    {"chunk_id": "d", "ticker": "NVDA", "form": "10-K", "report_date": "2025-01-26", "text": "Gross margin was 75.0% for fiscal year 2025."},
    {"chunk_id": "e", "ticker": "NVDA", "form": "8-K", "report_date": "2025-02-26", "text": "Revenue for fiscal 2025 was $128.0 billion."},
    {"chunk_id": "f", "ticker": "AMD", "form": "10-K", "report_date": "2025-12-27", "text": "Revenue for fiscal year 2025 was $34.6 billion."},
    {"chunk_id": "g", "ticker": "NVDA", "form": "10-K", "report_date": "2025-01-26", "text": "Data Center revenue for fiscal year 2025 was $115.2 billion."},
]


def _label(x, y):
    for c in find_conflicts(EV):
        if {c["a"]["chunk_id"], c["b"]["chunk_id"]} == {x, y}:
            return c["label"]


def test_conflict_types():
    assert _label("a", "e") == "genuine_contradiction"      # same company, period, scope, basis, different number
    assert _label("a", "b") == "different_period"           # annual vs quarter
    assert _label("a", "g") == "different_scope"            # total vs Data Center segment
    assert _label("c", "d") == "different_terminology"      # non-GAAP vs GAAP
    assert _label("a", "f") == "different_entity"           # NVIDIA vs AMD


def test_number_check():
    assert _numbers_ok("Revenue was $27 billion.", ["Revenue was $26.97 billion."])        # rounding ok
    assert not _numbers_ok("Revenue was $999 billion.", ["Revenue was $26.97 billion."])   # hallucinated


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
