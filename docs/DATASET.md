# Dataset

## Domain
Financial intelligence: five US semiconductor / technology companies (NVIDIA, AMD, Intel,
Microsoft, Apple), filings from 2023 onwards.

## Sources and formats

| Source | Format | How obtained | Licence / legality |
|---|---|---|---|
| 10-K annual reports, 10-Q quarterly reports | HTML (inline XBRL) | `scripts/download_sec.py` from SEC EDGAR | Public filings, freely downloadable from sec.gov |
| 8-K earnings press releases (exhibit 99.1, Item 2.02) | HTML | same script | same |
| XBRL company facts (structured financial values) | JSON | `data.sec.gov/api/xbrl/companyfacts` | same |
| Annual reports / investor presentations | PDF | downloaded by hand from company investor-relations sites (list below) | Company copyright: **not redistributed**, links only |

Provenance for every file (URL, accession number, filing date, period) is in `data/raw/manifest.jsonl`.
The raw files are not committed (size); re-create them with the download script.

### PDFs to add by hand (fill in)
| Company | Document | URL | Saved as |
|---|---|---|---|
| TODO | | | `data/raw/pdf/...` |

## Preprocessing
- HTML: scripts/styles and hidden inline-XBRL header removed, text extracted, whitespace normalised
- JSON: headline XBRL facts (revenue, net income, EPS, …) converted to sentences with period, form and accession number, so structured values can be retrieved and compared with prose
- PDF: text extracted with PyMuPDF (no OCR; scanned PDFs are not supported)
- TODO: chunking, dedup statistics (how many exact / near duplicates found)

## Scope and limitations
- 5 companies, ~2023–2026, English only, US-GAAP reporting
- Fiscal years differ per company (e.g. NVIDIA's fiscal year ends in late January, Microsoft's in June) → a known source of *apparent* contradictions, handled in Part E
- Tables lose their structure when converted to text
- No personal data beyond names of executives as published in the public filings
