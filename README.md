# NP-ADMET Bench

**Leakage-aware benchmark for ADMET prediction under natural-product chemical-space shift.**

Small molecules from natural products (NPs) are a large, chemically distinct slice of drug-discovery space, yet nearly all public ADMET benchmarks are dominated by synthetic compounds. This repository accompanies a study asking a narrow question: when the test set is NP-dominated and scaffolds are held out, how much of the reported regression comes from the *representation* rather than from model capacity, calibration, or data filtering? Everything needed to rebuild the eight endpoint tables, the four data partitions, every number in the paper and every figure is in this repository.

Companion manuscript: *Natural-product ADMET: representation sets the ceiling* (under review, *J. Med. Chem.*).

## Headline results (all reproducible from `results/`)

| Quantity | Value |
|---|---|
| Endpoints generated | 8 (solubility, logD, PPB, t½ micro, Vdss, hERG, CYP3A4, CYP2D6) |
| Labeled records in the eight endpoints | 132,956 (245,528 across all surveyed endpoints) |
| NP share of labeled records | 2.1–9.0% (Vdss 61.8% exploratory, excluded from primary analysis) |
| ECFP4 + LightGBM AUROC, four partitions | 0.773 (random) / 0.662 (scaffold) / 0.456 (temporal) / 0.579 (NP cold start) |
| Descriptors on top of ECFP4 | +0.034 (random) / +0.092 (NP cold start) |
| Capacity control (matched tuning budget minus baseline) | +0.008 / +0.016 |
| Representation share of the gain | 70% / 74% |
| Δgap after near-duplicate filtering | median −0.017 (all eight endpoints) |

## Layout

```
code/src/                    core library (standardisation, NP index, ChEMBL client, endpoint aggregation)
code/scripts/                numbered pipeline: extraction -> splits -> baselines -> ablations -> figures
code/scripts/44_verify_figures.py   self-contained check of the released artwork (size, dpi, mode, fonts)
code/scripts/manuscript/     helpers that build the Word manuscript and SI (need sources not shipped here)
splits/                      molecule-to-role tables, 8 endpoints x 4 partitions x 5 seeds
data/                        per-endpoint label tables (InChIKey, SMILES, label, unit, source record)
data/processed/              assembled benchmark tables used by the scripts (adds scaffold,
                             NP flags and per-record aggregation), plus molecule_year.parquet
results/figures/             Figures 1-5 (PNG/TIFF/PDF) + TOC graphic + every plotting CSV
results/pilot/               baseline and model-comparison tables, seed-level paired differences
results/ablation/            duplicate-filtering, equal-n and randomness controls, scaffold-overlap audit
results/uncertainty/         calibration, conformal intervals, similarity strata, selective prediction
results/herg_external/       external hERG evaluation (InChIKey + label table only)
docs/                        analysis plan (frozen before modelling), data card, licence terms, decision log
```

Two notes on what is where. The tables in `splits/` are the released role
assignments, kept outside `data/` because no script reads them at run time — the
pipeline recomputes each split deterministically from the seed, so the files are
for inspection or for reuse in your own code (copy them to `data/splits/` if you
want them found by `src/config.py`). `code/scripts/42_compose_jmc_figures.py` is
the earlier seven-panel composite set kept for provenance; it writes to
`results/composite_v1/` and is not what produced the published figures.

## Reproducing

Python 3.11; `requirements.txt` pins the exact versions used (RDKit 2026.9.2, LightGBM 4.7.0, Chemprop 2.3.1, torch 2.11.0).

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. fetch the ChEMBL activity records (writes data/raw/chembl_api/*.jsonl)
python code/scripts/04_extract.py solubility logd t12_micro ppb vdss herg cyp3a4 cyp2d6

# 2. standardise molecules, then assemble the endpoint tables
(cd code && python -m src.molecules)      # writes data/processed/molecules.parquet
python code/scripts/05_feasibility.py     # writes data/processed/<endpoint>.parquet + table1_endpoints.csv

# 3. rerun the headline baseline; splits are built inside this script from the seed
python code/scripts/07_pilot.py --endpoints solubility --seeds 42 --models lgbm

# 4. summaries, ablations, uncertainty
python code/scripts/22_seed_summary.py
python code/scripts/25_repr_ablation.py
python code/scripts/29_hparam_control.py
python code/scripts/30_uncertainty.py
python code/scripts/32_ablation_controls.py

# 5. figures and graphical abstract (both write into results/figures/)
python code/scripts/43_redraw_jmc_figures_vivid.py
python code/scripts/49_toc_graphic.py

# 6. check the artwork against the submission requirements
python code/scripts/44_verify_figures.py   # expect {"overall": "PASS"}
```

Steps 1–2 need `data/raw` (ChEMBL 37 dump plus the NP structure files), which is
not redistributed here; `docs/data_manifest.csv` lists versions, URLs and sha256 so
the cache can be rebuilt. The assembled tables in `data/processed/` are shipped, so
steps 3–6 run without any raw download — that is the shortest path to a number or a
figure in the paper. ECFP4 and descriptor matrices are computed on demand on the
first pass through `07_pilot.py` and cached under `data/processed/features/`, so that
first run takes appreciably longer than the ones after it.
`docs/analysis_plan_v1.md` was frozen before any model was fitted and records the
pre-registered decisions (60/15/10/15 split ratios, paired-difference testing, no
leaderboard ranking).

`44_verify_figures.py` checks every released figure and the TOC graphic: 600 dpi,
RGB, LZW-compressed TIFF, 7.2 in PDF width (3.25 in for the TOC), and no missing
font embeddings. It rewrites `results/figures/figure_file_audit.json`.

## Splitting conventions (please follow these if you reuse the benchmark)

- Scaffold split: Murcko scaffolds are ordered by size and greedily assigned to the role with the largest remaining molecule deficit, fixing 60/15/10/15. Random per-molecule assignment of scaffolds makes the test fraction drift between 10% and 59% and is not reproducible across papers.
- NP cold start: all NPs form the test set (`role="test"`), non-NP hold-outs form the in-domain control (`role="test_id"`).
- Model comparisons are decided by per-seed paired differences with 95% CIs, never by ranking a leaderboard.
- All label cleaning goes through `src/data.py::load_endpoint`.

## Data sources and licences

| Source | Version | Licence |
|---|---|---|
| ChEMBL | 37 | CC BY-SA 4.0 |
| COCONUT | 12-2026 | CC BY 4.0 |
| LOTUS | 2026 release | CC0 / CC BY 4.0 |
| NPAtlas | 2026 release | CC BY 4.0 |
| CardioTox (external hERG) | as published | see note below |

Code is MIT; everything under `code/` is covered by `LICENSE`. Data files are not: the split tables and label tables are derived from ChEMBL and carry CC BY-SA 4.0, while tables and figures generated here are CC BY 4.0. `NOTICE` states the per-directory breakdown; `docs/DATA_LICENSE.md` has the longer version.

The external hERG subset is distributed as an **InChIKey-plus-label table only**; the source licence does not permit redistribution of the underlying structures. Obtain full records from the original provider.

## Citation

```bibtex
@misc{npadmetbench2026,
  title  = {NP-ADMET Bench: a leakage-aware benchmark for ADMET prediction in natural-product chemical space},
  author = {He, Yibo and others},
  year   = {2026},
  note   = {Companion code and data for the manuscript submitted to J. Med. Chem.}
}
```

Please also cite the manuscript once it is published. A Zenodo DOI will be minted from the tagged release.

## Contact

Issues and questions: open a GitHub issue. Correspondence about the manuscript: see the corresponding author listed in the paper.
