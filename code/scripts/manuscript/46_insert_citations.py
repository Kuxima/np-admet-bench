"""Insert numbered citations and rebuild the reference list in citation order.

Every DOI below was resolved against the Crossref record (see
docs/ref_doi_check.json and docs/ref_doi_fix_log.md). The earlier working list
carried a retracted article (10.1021/acs.jmedchem.4c01257, retraction notice
10.1021/acs.jmedchem.5c03333) and one wrong DOI (Atanasov ...-0 vs ...-z);
both are corrected here.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MD = ROOT / "docs" / "manuscript_v2.md"

BIB = {
    1: "Atanasov, A. G.; Zotchev, S. B.; Dirsch, V. M.; Supuran, C. T. Natural Products in Drug Discovery: Advances and Opportunities. *Nat. Rev. Drug Discovery* **2021**, *20*, 200–216. DOI: 10.1038/s41573-020-00114-z.",
    2: "Bender, A.; Cortés-Ciriano, I. Artificial Intelligence in Drug Discovery: What Is Realistic, What Are Illusions? Part 1: Ways to Make an Impact, and Why We Are Not There Yet. *Drug Discovery Today* **2021**, *26*, 511–524. DOI: 10.1016/j.drudis.2020.12.009.",
    3: "Zdrazil, B.; Felixberger, J.; Guha, R.; et al. The ChEMBL Database in 2023: A Drug Discovery Platform Spanning Multiple Bioactivity Data Types and Time Periods. *Nucleic Acids Res.* **2024**, *52*, D1180–D1192. DOI: 10.1093/nar/gkad1004.",
    4: "Sorokina, M.; Merseburger, P.; Rajan, K.; Yirik, M. A.; Steinbeck, C. COCONUT Online: Collection of Open Natural Products Database. *J. Cheminf.* **2021**, *13*, 2. DOI: 10.1186/s13321-020-00478-9.",
    5: "Rutz, A.; Sorokina, M.; Galgonek, J.; et al. The LOTUS Initiative for Open Knowledge Management in Natural Products Research. *eLife* **2022**, *11*, e70780. DOI: 10.7554/eLife.70780.",
    6: "van Santen, J. A.; Poynton, E. F.; Iskakova, D.; et al. The Natural Products Atlas 2.0: A Database of Microbially Derived Natural Products. *Nucleic Acids Res.* **2022**, *50*, D1317–D1323. DOI: 10.1093/nar/gkab941.",
    7: "Boldini, D.; Ballabio, D.; Consonni, V.; Todeschini, R.; Grisoni, F.; Sieber, S. A. Effectiveness of Molecular Fingerprints for Exploring the Chemical Space of Natural Products. *J. Cheminf.* **2024**, *16*, 35. DOI: 10.1186/s13321-024-00830-3.",
    8: "Brown, B. P. What Does Generalizable AI in Drug Discovery Really Mean? *J. Med. Chem.* **2026**, ASAP. DOI: 10.1021/acs.jmedchem.6c01918.",
    9: "Bemis, G. W.; Murcko, M. A. The Properties of Known Drugs. 1. Molecular Frameworks. *J. Med. Chem.* **1996**, *39*, 2887–2893. DOI: 10.1021/jm9602928.",
    10: "Sheridan, R. P. Time-Split Cross-Validation as a Method for Estimating the Goodness of Prospective Prediction. *J. Chem. Inf. Model.* **2013**, *53*, 783–790. DOI: 10.1021/ci400084k.",
    11: "Rogers, D.; Hahn, M. Extended-Connectivity Fingerprints. *J. Chem. Inf. Model.* **2010**, *50*, 742–754. DOI: 10.1021/ci100050t.",
    12: "RDKit: Open-Source Cheminformatics Software. https://www.rdkit.org (accessed 2026-12-09).",
    13: "Ke, G.; Meng, Q.; Finley, T.; et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *Adv. Neural Inf. Process. Syst.* **2017**, *30*, 3146–3154.",
    14: "Yang, K.; Swanson, K.; Jin, W.; et al. Analyzing Learned Molecular Representations for Property Prediction. *J. Chem. Inf. Model.* **2019**, *59*, 3370–3388. DOI: 10.1021/acs.jcim.9b00237.",
    15: "Chithrananda, S.; Grand, G.; Ramsundar, B. ChemBERTa: Large-Scale Self-Supervised Pretraining for Molecular Property Prediction. *arXiv* **2020**, 2010.09885. DOI: 10.48550/arXiv.2010.09885.",
    16: "Wu, Z.; Ramsundar, B.; Feinberg, E. N.; et al. MoleculeNet: A Benchmark for Molecular Machine Learning. *Chem. Sci.* **2018**, *9*, 513–530. DOI: 10.1039/C7SC02664A.",
    17: "Huang, K.; Fu, T.; Gao, W.; et al. Therapeutics Data Commons: Machine Learning Datasets and Tasks for Drug Discovery and Development. *Proc. NeurIPS Datasets and Benchmarks Track* **2021**.",
    18: "Vovk, V.; Gammerman, A.; Shafer, G. *Algorithmic Learning in a Random World*; Springer: New York, **2005**. DOI: 10.1007/b138862.",
    19: "Norinder, U.; Carlsson, L.; Boyer, S.; Eklund, M. Introducing Conformal Prediction in Predictive Modeling. A Transparent and Flexible Alternative to Applicability Domain Determination. *J. Chem. Inf. Model.* **2014**, *54*, 1596–1603. DOI: 10.1021/ci5001168.",
    20: "Angelopoulos, A. N.; Bates, S. A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. *arXiv* **2021**, 2107.07511. DOI: 10.48550/arXiv.2107.07511.",
    21: "Li, P.; Hua, L.; Ma, Z.; et al. Conformalized Graph Learning for Molecular ADMET Property Prediction and Reliable Uncertainty Quantification. *J. Chem. Inf. Model.* **2024**, *64*, 8705–8717. DOI: 10.1021/acs.jcim.4c01139.",
    22: "Platt, J. Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods. In *Advances in Large Margin Classifiers*; Smola, A., Bartlett, P., Schölkopf, B., Schuurmans, D., Eds.; MIT Press: Cambridge, MA, **1999**; pp 61–74.",
    23: "Zadrozny, B.; Elkan, C. Transforming Classifier Scores into Accurate Multiclass Probability Estimates. In *Proceedings of the Eighth ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*; ACM: New York, **2002**; pp 694–699.",
    24: "Wang, Y.-C.; Li, T.-Z.; Chen, J.-J. Large-Scale and Systematic Prediction of ADMET Properties through Heterogeneous Network and Kernel-Based Deep Learning. *J. Chem. Inf. Model.* **2026**, *66*, 14697–14705. DOI: 10.1021/acs.jcim.6c01629.",
    25: "Feinberg, E. N.; Joshi, E.; Pande, V. S.; Cheng, A. C. Improvement in ADMET Prediction with Multitask Deep Featurization. *J. Med. Chem.* **2020**, *63*, 8835–8848. DOI: 10.1021/acs.jmedchem.9b02187.",
    26: "Han, H.; Shaker, B.; Lee, J. H.; et al. Employing Automated Machine Learning (AutoML) Methods to Facilitate the In Silico ADMET Properties Prediction. *J. Chem. Inf. Model.* **2025**, *65*, 3215–3225. DOI: 10.1021/acs.jcim.4c02122.",
    27: "Chupakhin, V.; DiBella, J. Descriptor-First Approach for ADMET Prediction in the PolarisHub Antiviral Challenge. *J. Chem. Inf. Model.* **2026**, *66*, 406–412. DOI: 10.1021/acs.jcim.5c02094.",
    28: "Li, X.; Chen, L.; Yu, H.; et al. CLaSP: A Contrastive Learning-Guided Latent Scoring Platform for Comprehensive Drug-Likeness Evaluation. *J. Med. Chem.* **2025**, *68*, 16750–16765. DOI: 10.1021/acs.jmedchem.5c01618.",
    29: "CardioTox integrated hERG dataset; provenance and licence terms are given in Supporting Information S12.",
}

# (anchor, marker, mode) -- mode "after" appends the superscript after the anchor,
# mode "replace" swaps the anchor for the new text.
EDITS = [
    ("before medicinal chemistry can rescue it.", "^1,2^", "after"),
    ("has only 1,086 molecules in total.", "^3^", "after"),
    ("can give substantially different similarity orderings for NPs",
     "^7^", "after"),
    ("without a mechanism or a remedy.", "^2,8^", "after"),
    ("and the realised test fraction drifts with the seed.", "^9,10^", "after"),
    ("245,528 curated endpoint records (Figure 1A).", "^3,4,5,6^", "after"),
    ("Five representations were compared under an identical LightGBM budget",
     "^11,12,13^", "after"),
    ("Deep baselines do not overturn the ordering:",
     "^14,15^", "after"),
    ("Post-hoc calibration was fitted on the validation split and evaluated on test (Figure 5A).",
     "^22,23^", "after"),
    ("Split conformal prediction shows the same pattern more sharply (Figure 5B).",
     "^18,19,20,21^", "after"),
    ("present in the CardioTox integrated dataset but absent from ChEMBL",
     "^29^", "after"),
    ("Benchmark suites standardise the data side",
     "", "never"),
]

INSERT_PARAGRAPH_BEFORE = "### Representation, not capacity, sets the attainable accuracy"
NEW_PARAGRAPH = (
    "Prior ADMET benchmark work has mostly compared model families on a fixed split: "
    "MoleculeNet^16^ and TDC^17^ standardise the datasets themselves, while unified multitask "
    "frameworks^24^, multitask deep featurisation^25^, AutoML pipelines^26^, descriptor-first "
    "baselines^27^ and contrastive drug-likeness scoring^28^ each report gains within one "
    "benchmarking protocol. None of them reports the partition-controlled decomposition that "
    "would let a reader attribute a gain to representation rather than to capacity.\n\n"
)


def main() -> None:
    text = MD.read_text(encoding="utf-8")

    for anchor, marker, mode in EDITS:
        if mode == "never":
            continue
        if text.count(anchor) != 1:
            raise SystemExit(f"anchor not unique ({text.count(anchor)}): {anchor}")
        if mode == "after":
            text = text.replace(anchor, anchor + marker)

    if text.count(INSERT_PARAGRAPH_BEFORE) != 1:
        raise SystemExit("paragraph insertion anchor not unique")
    text = text.replace(INSERT_PARAGRAPH_BEFORE, NEW_PARAGRAPH + INSERT_PARAGRAPH_BEFORE)

    refs_block = "\n\n".join(f"({n}) {BIB[n]}" for n in sorted(BIB))
    text = re.sub(
        r"## References\n\n.*?(?=\n---\n\n## Items)",
        "## References\n\n" + refs_block + "\n",
        text,
        flags=re.S,
    )
    if "## References" not in text or "(29)" not in text:
        raise SystemExit("reference block replacement failed")
    MD.write_text(text, encoding="utf-8")
    print("citations inserted; references rebuilt with", len(BIB), "entries")


if __name__ == "__main__":
    main()
