"""Ask about the right mail: label the ones the model is least sure of.

Hand-labelling mail is the slow part. Uncertainty sampling (Settles, 2009) picks the mail whose
predicted kind has the highest entropy, so each label teaches the model the most. `curve` measures
it: from 20 labels, adding 20 at a time by uncertainty against at random, macro-F1 on unseen mail
after each round. `suggest` lists the real, unlabelled mail to label next.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .. import config
from .classify import TfidfModel


def entropy(proba: np.ndarray) -> np.ndarray:
    p = np.clip(proba, 1e-9, 1)
    return -(p * np.log(p)).sum(axis=1)


def curve(pool: pd.DataFrame, test: pd.DataFrame, start: int = 20, step: int = 20, rounds: int = 12,
          seed: int = config.SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for strategy in ("random", "uncertainty"):
        labelled = list(rng.choice(len(pool), start, replace=False))
        for r in range(rounds + 1):
            train = pool.iloc[labelled]
            if train["kind"].nunique() < 2:
                labelled += list(rng.choice(np.setdiff1d(np.arange(len(pool)), labelled), step, replace=False))
                continue
            model = TfidfModel(seed).fit(train)
            pred = model.predict(test)
            rows.append({"strategy": strategy, "labels": len(labelled),
                         "macro_f1": f1_score(test["kind"], pred["kind_pred"], average="macro")})
            unlabelled = np.setdiff1d(np.arange(len(pool)), labelled)
            if strategy == "random":
                picked = rng.choice(unlabelled, step, replace=False)
            else:
                proba = model.predict(pool.iloc[unlabelled])[[c for c in pred.columns if c.startswith("p_") and c != "p_act"]].to_numpy()
                picked = unlabelled[np.argsort(entropy(proba))[::-1][:step]]
            labelled += list(picked)
    return pd.DataFrame(rows)


def suggest(model: TfidfModel, unlabelled: pd.DataFrame, n: int = 25) -> pd.DataFrame:
    """The real mail to label next: most uncertain first."""
    pred = model.predict(unlabelled)
    proba = pred[[c for c in pred.columns if c.startswith("p_") and c != "p_act"]].to_numpy()
    order = np.argsort(entropy(proba))[::-1][:n]
    picked = unlabelled.iloc[order][["id", "received_at", "sender_name", "subject"]].copy()
    picked["model_guess"] = pred["kind_pred"].iloc[order].to_numpy()
    picked["kind"] = ""
    return picked


def plot(curve_frame: pd.DataFrame):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.6))
    for strategy, part in curve_frame.groupby("strategy"):
        ax.plot(part["labels"], part["macro_f1"], marker="o", label=strategy)
    ax.set_xlabel("Mails labelled")
    ax.set_ylabel("Macro F1 on unseen mail")
    ax.set_title("Labelling the least certain mail first")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = config.FIGURES / "mail_active_learning.png"
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
