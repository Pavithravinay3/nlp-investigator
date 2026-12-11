# Intelligent Multi-Document Investigation System — Financial Intelligence

NLP Examination WS2026, SRH Hochschule Heidelberg.

Investigates SEC filings (10-K, 10-Q, earnings press releases, XBRL financial facts) of
NVIDIA, AMD, Intel, Microsoft and Apple: connects information across documents, detects
contradictions, separates facts / conflicts / inferences / missing information, and
verifies its own answers against the evidence.

## Repository layout

```
config.yaml              all tunable parameters (Part G)
scripts/download_sec.py  reproducible dataset download from SEC EDGAR
src/investigator/        the system (see src/investigator/stubs_overview.md)
app/streamlit_app.py     examiner demo
eval/                    ≥50 test queries, ground truth, evaluation scripts
experiments/             Part G experiment scripts + result CSVs
docs/                    REPORT.md, DATASET.md, AI_USAGE.md
PLAN.md                  schedule until the exam
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
# optional local LLM:
#   install Ollama from https://ollama.com, then: ollama pull qwen2.5:3b-instruct
```

## Get the data

```bash
python scripts/download_sec.py --user-agent "Your Name your.email@example.com"
```
The SEC requires a User-Agent with name and e-mail. Then add PDFs by hand: see `docs/DATASET.md`.

## Run

```bash
python -m investigator.pipeline build      # TODO: ingest + index
streamlit run app/streamlit_app.py
python eval/run_eval.py                     # TODO
```

## Documentation
- Technical report: `docs/REPORT.md`
- Dataset provenance and limitations: `docs/DATASET.md`
- AI usage declaration: `docs/AI_USAGE.md`
