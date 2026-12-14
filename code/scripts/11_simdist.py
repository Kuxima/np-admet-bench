"""Export per-molecule max-similarity to the training set for the NP cold-start regime."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C  # noqa: E402
from src import data as D  # noqa: E402
from src import models as M  # noqa: E402
from src import splits as S  # noqa: E402

OUT = C.RESULTS / "audit"


def main() -> None:
    years = pd.read_parquet(C.PROCESSED / "molecule_year.parquet")
    frames = []
    for ep in ("solubility", "logd", "ppb", "t12_micro", "vdss", "herg", "cyp3a4", "cyp2d6"):
        df = D.load_endpoint(ep, years)
        X = M.load_features(df, C.PROCESSED / "features" / f"{ep}_ecfp4.npy")
        asg = S.build_all(df, np_col="is_np_any")
        tr = (asg["np_coldstart"] == "train").values
        for role, grp in (("test", "NP"), ("test_id", "nonNP")):
            te = (asg["np_coldstart"] == role).values
            if te.sum() == 0:
                continue
            _, sim = M._tanimoto_topk(X[te], X[tr], k=1)
            frames.append(pd.DataFrame({"endpoint": ep, "group": grp,
                                        "molecule_chembl_id": df.loc[te, "molecule_chembl_id"].values,
                                        "sim": sim[:, 0]}))
        print(ep, "done")
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(OUT / "similarity_distribution.csv", index=False, encoding="utf-8-sig")
    print(out.groupby(["endpoint", "group"]).sim.describe().round(3).to_string())
    print("saved", OUT / "similarity_distribution.csv")


if __name__ == "__main__":
    main()

