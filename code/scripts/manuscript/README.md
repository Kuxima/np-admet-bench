# Manuscript build helpers

These scripts produce the submission package (Word manuscript, Supporting
Information, citation insertion). They are **not** part of the benchmark
pipeline and they are **not** runnable from this repository alone, because the
manuscript sources they read (`docs/manuscript_v2.md`, `docs/supporting_information.md`)
are not distributed here — only `docs/*` files listed in the top-level README are.

| script | what it does | needs |
|---|---|---|
| `44_make_submission_docx.py` | pandoc + python-docx: Letter, 1 in margins, TNR 12, double spacing, line numbers | `docs/manuscript_v2.md`, pandoc |
| `46_insert_citations.py` | inserts `^n^` superscript citation markers in first-appearance order | `docs/manuscript_v2.md` |
| `47_build_supporting_information.py` | builds SI S1–S12 tables from the frozen result CSVs | `results/**` |
| `47b_patch_si.py` | one-off patch for three table-level bugs in `47` | `47_build_supporting_information.py` |
| `48_si_docx.py` | SI Word file: TNR 10, 1.15 spacing, 8 pt table text | `docs/supporting_information.md` |

Paths are resolved from the repository root, so nothing here depends on the
original working directory. If you adapt the pipeline to your own manuscript,
these are the scripts you would edit.

`44` in the parent directory (`code/scripts/44_verify_figures.py`) is a different,
self-contained script that checks the released figure files and does run from
this repository.