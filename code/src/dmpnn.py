"""D-MPNN baseline (Chemprop 2.x) sharing the benchmark's split/role interface."""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_EPOCHS = 40
BATCH = 64


class DMPNNModel:
    """Chemprop D-MPNN wrapped to look like the other baselines."""

    def __init__(self, task: str, seed: int = 42, epochs: int = DEFAULT_EPOCHS,
                 batch_size: int = BATCH, hidden: int = 300, depth: int = 3,
                 num_workers: int = 0, lr: float = 1e-4, patience: int = 10):
        self.task = task
        self.seed = seed
        self.epochs = epochs
        self.batch_size = batch_size
        self.hidden = hidden
        self.depth = depth
        self.num_workers = num_workers
        self.lr = lr
        self.patience = patience
        self.name = "dmpnn_chemprop"

    # ------------------------------------------------------------------ #
    def _make_loader(self, smis, y=None, shuffle=False):
        from chemprop import data, featurizers

        featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()
        if y is None:
            dps = [data.MoleculeDatapoint.from_smi(s) for s in smis]
        else:
            dps = [data.MoleculeDatapoint.from_smi(s, y=np.array([float(v)])) for s, v in zip(smis, y)]
        ds = data.MoleculeDataset(dps, featurizer)
        ds.cache = True  # pre-compute MolGraphs once instead of every epoch
        return data.build_dataloader(ds, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=shuffle)

    def fit(self, X, y, task, X_val=None, y_val=None, smiles=None, smiles_val=None):
        """X is ignored; `smiles` carries the molecules (kept for API symmetry)."""
        import torch
        from chemprop import models, nn
        from lightning import pytorch as pl
        from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
        import tempfile

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        train_loader = self._make_loader(smiles, y, shuffle=True)
        val_loader = self._make_loader(smiles_val, y_val) if smiles_val is not None else None

        mpnn = models.MPNN(
            message_passing=nn.BondMessagePassing(d_h=self.hidden, depth=self.depth),
            agg=nn.MeanAggregation(),
            predictor=(nn.RegressionFFN(n_tasks=1, input_dim=self.hidden)
                       if self.task == "regression"
                       else nn.BinaryClassificationFFN(n_tasks=1, input_dim=self.hidden)),
            batch_norm=True,
        )
        # Chemprop's default optimizer is Adam at 1e-4; allow a learning-rate override.
        if abs(self.lr - 1e-4) > 1e-12:
            mpnn.configure_optimizers = lambda: torch.optim.Adam(
                mpnn.parameters(), lr=self.lr)

        ckpt_dir = tempfile.mkdtemp(prefix="dmpnn_ckpt_")
        ckpt = ModelCheckpoint(dirpath=ckpt_dir, monitor="val_loss", mode="min",
                               save_top_k=1, filename="best")
        callbacks = [ckpt]
        if val_loader is not None and self.patience > 0:
            callbacks.append(EarlyStopping(monitor="val_loss", mode="min",
                                           patience=self.patience))
        self.ckpt_dir = ckpt_dir

        trainer = pl.Trainer(
            max_epochs=self.epochs,
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            logger=False,
            enable_checkpointing=True,
            enable_progress_bar=False,
            enable_model_summary=False,
            deterministic=False,
            callbacks=callbacks,
        )
        trainer.fit(mpnn, train_dataloaders=train_loader, val_dataloaders=val_loader)
        # restore the best epoch instead of keeping the last one
        if val_loader is not None and ckpt.best_model_path:
            state = torch.load(ckpt.best_model_path, map_location="cpu", weights_only=False)
            mpnn.load_state_dict(state["state_dict"])
            mpnn.eval()
        self.model = mpnn
        self.trainer = trainer
        return self

    def predict(self, X, smiles=None):
        out = self.trainer.predict(self.model, dataloaders=self._make_loader(smiles))
        pred = np.concatenate([o.reshape(-1) for o in out]).astype(float)
        return pred

