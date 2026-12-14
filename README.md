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
code/src/             core library (standardisation, NP index, ChEMBL client, endpoint aggregation)
code/scripts/         numbered pipeline: extraction -> splits -> baselines -> ablations -> figures
splits/               molecule-to-role tables, 8 endpoints x 4 partitions x 5 seeds
data/                 per-endpoint label tables (InChIKey, SMILES, label, unit, source record)
results/figures/      Figures 1-5 (PNG/TIFF/PDF) + TOC graphic + every plotting CSV
results/pilot/        baseline and model-comparison tables, seed-level paired differences
results/ablation/     duplicate-filtering, equal-n and randomness controls, scaffold-overlap audit
results/uncertainty/  calibration, conformal intervals, similarity strata, selective prediction
results/herg_external/ external hERG evaluation (InChIKey + label table only)
docs/                 analysis plan (frozen before modelling), data card, licence terms, decision log
```

## Reproducing

Python 3.11; `requirements.txt` pins the exact versions used (RDKit 2026.9.2, LightGBM 4.7.0, Chemprop 2.3.1, torch 2.11.0).

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. rebuild endpoint tables from cached ChEMBL records (needs data/raw, not shipped)
python code/scripts/04_extract.py solubility logd ppb t12_micro vdss herg cyp3a4 cyp2d6
python -m src.molecules

# 2. rebuild the four partitions for each endpoint and seed
python -m src.splits --endpoint solubility --seed 0

# 3. rerun the headline baseline (this is what `Figure_2_performance.csv` contains)
python code/scripts/07_pilot.py

# 4. ablations, uncertainty, figures
python code/scripts/25_repr_ablation.py
python code/scripts/29_hparam_control.py
python code/scripts/30_uncertainty.py
python code/scripts/32_ablation_controls.py
python code/scripts/42_compose_jmc_figures.py      # Figures 1-5
python code/scripts/49_toc_graphic.py              # graphical abstract
```

Raw ChEMBL 37 releases and the NP structure sources are not redistributed here; `docs/data_manifest.csv` lists versions, URLs and sha256 so the cache can be rebuilt. `docs/analysis_plan_v1.md` was frozen before any model was fitted and records the pre-registered decisions (60/15/10/15 split ratios, paired-difference testing, no leaderboard ranking).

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

Code is MIT. Split tables, predictions and summary tables generated here are CC BY 4.0. Anything derived from ChEMBL inherits CC BY-SA 4.0 and must be redistributed under the same terms — see `docs/DATA_LICENSE.md`.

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
