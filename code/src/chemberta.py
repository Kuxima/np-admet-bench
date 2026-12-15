"""ChemBERTa (77M, MTR) fine-tuning baseline.

Truncated SMILES -> pretrained encoder -> single-output head. Same role in the
benchmark as Chemprop's D-MPNN: a pretrained SMILES model with a small tuning
budget (fixed epochs, early stopping on the validation split only).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

CKPT = Path(os.environ.get("CHEMBERTA_CKPT", Path(__file__).resolve().parents[2] / "models" / "chemberta-77m-mtr"))


class ChemBERTaModel:
    def __init__(self, task: str, seed: int = 42, epochs: int = 8, batch_size: int = 32,
                 lr: float = 2e-5, max_len: int = 128, device: str | None = None):
        self.task = task
        self.seed = seed
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.max_len = max_len
        self.name = "chemberta"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # ---- internals -------------------------------------------------------
    def _load(self):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(str(CKPT))
        self.net = AutoModelForSequenceClassification.from_pretrained(
            str(CKPT), num_labels=1, ignore_mismatched_sizes=True).to(self.device)

    def _encode(self, smiles):
        return self.tok(list(smiles), padding=True, truncation=True,
                        max_length=self.max_len, return_tensors="pt")

    @torch.no_grad()
    def predict(self, smiles, batch_size: int | None = None):
        self.net.eval()
        bs = batch_size or self.batch_size * 4
        out = []
        for s in range(0, len(smiles), bs):
            enc = {k: v.to(self.device) for k, v in self._encode(smiles[s:s + bs]).items()}
            logit = self.net(**enc).logits.squeeze(-1)
            out.append(logit.detach().cpu().numpy())
        z = np.concatenate(out)
        return 1.0 / (1.0 + np.exp(-z)) if self.task == "classification" else z

    def fit(self, X, y, task, X_val=None, y_val=None, smiles=None, smiles_val=None):
        import torch.nn as nn
        from sklearn.metrics import mean_squared_error, roc_auc_score

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self._load()
        self.task = task
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=0.01)
        lossf = nn.BCEWithLogitsLoss() if task == "classification" else nn.MSELoss()
        y = np.asarray(y, dtype=np.float32)
        n = len(smiles)
        rng = np.random.default_rng(self.seed)
        best, best_state, best_ep = -np.inf, None, -1

        for ep in range(self.epochs):
            self.net.train()
            order = rng.permutation(n)
            tot = 0.0
            for s in range(0, n, self.batch_size):
                idx = order[s:s + self.batch_size]
                enc = {k: v.to(self.device) for k, v in self._encode([smiles[i] for i in idx]).items()}
                target = torch.tensor(y[idx], device=self.device)
                logit = self.net(**enc).logits.squeeze(-1)
                loss = lossf(logit, target)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                tot += float(loss) * len(idx)
            if smiles_val is not None and len(smiles_val):
                pred = self.predict(smiles_val)
                if task == "classification" and len(np.unique(y_val)) > 1:
                    score = roc_auc_score(y_val, pred)
                else:
                    score = -mean_squared_error(y_val, pred)
                improved = score > best
                print(f"    ep{ep+1} train={tot/n:.4f} val={score:.4f}"
                      f"{' *' if improved else ''}", flush=True)
                if improved:
                    best, best_ep = score, ep
                    best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                print(f"    ep{ep+1} train={tot/n:.4f}", flush=True)
        if best_state is not None:
            self.net.load_state_dict(best_state)
            print(f"    restored epoch {best_ep+1} (val={best:.4f})", flush=True)
        return self
