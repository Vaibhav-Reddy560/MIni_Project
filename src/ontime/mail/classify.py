"""What kind of mail is this, and will this student act on it?

Two models, simplest first:

* TF-IDF (words and character n-grams over sender, subject and body) with logistic regression —
  the cheap, strong baseline word-based mail filtering has always been (Sahami et al., 1998).
* DistilBERT (Sanh et al., 2019) fine-tuned with two heads on one encoder: the kind (event, task,
  update, ignore) and the chance of acting on it. Small enough to train on a laptop, so mail never
  leaves it.

"Act" is learned from the student's own decisions on PathOS's suggestions — added or dismissed —
the labels PathOS already records for free.
"""
from __future__ import annotations

import math
import time

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .. import config
from .data import KINDS


class TfidfModel:
    def __init__(self, seed: int = config.SEED) -> None:
        self.words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=40_000)
        self.chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=60_000)
        self.kind = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced")
        self.act = LogisticRegression(C=2.0, max_iter=2000, class_weight="balanced")
        self.seed = seed
        self.act_fitted = False

    def _x(self, texts, fit: bool = False):
        if fit:
            return hstack([self.words.fit_transform(texts), self.chars.fit_transform(texts)]).tocsr()
        return hstack([self.words.transform(texts), self.chars.transform(texts)]).tocsr()

    def fit(self, frame: pd.DataFrame) -> "TfidfModel":
        X = self._x(frame["model_text"], fit=True)
        has_kind = frame["kind"].notna().to_numpy()
        self.kind.fit(X[has_kind], frame.loc[has_kind, "kind"])
        has_act = frame["act"].notna().to_numpy()
        if has_act.sum() >= 10 and frame.loc[has_act, "act"].nunique() > 1:
            self.act.fit(X[has_act], frame.loc[has_act, "act"].astype(int))
            self.act_fitted = True
        return self

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        X = self._x(frame["model_text"])
        proba = self.kind.predict_proba(X)
        out = pd.DataFrame(proba, columns=[f"p_{c}" for c in self.kind.classes_], index=frame.index)
        out["kind_pred"] = self.kind.classes_[proba.argmax(1)]
        out["p_act"] = self.act.predict_proba(X)[:, 1] if self.act_fitted else np.nan
        return out

    def top_words(self, kind: str, n: int = 12) -> list[str]:
        names = np.concatenate([self.words.get_feature_names_out(), self.chars.get_feature_names_out()])
        row = list(self.kind.classes_).index(kind)
        coefficients = self.kind.coef_[row]
        word_count = len(self.words.get_feature_names_out())
        order = np.argsort(coefficients[:word_count])[::-1][:n]
        return [names[i] for i in order]

    def save(self, path=None):
        path = path or config.MODELS / "mail" / "tfidf.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path


# ---------------------------------------------------------------------------------------------
# DistilBERT, two heads

BERT_NAME = "distilbert-base-uncased"


def _torch():
    import torch
    from torch import nn

    return torch, nn


class TwoHeadBert:
    """DistilBERT encoder → [CLS] → kind logits (4) and act logit (1)."""

    def __init__(self, name: str = BERT_NAME, max_length: int = 128) -> None:
        torch, nn = _torch()
        from transformers import AutoModel, AutoTokenizer

        self.name, self.max_length = name, max_length
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        encoder = AutoModel.from_pretrained(name)
        hidden = encoder.config.hidden_size

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = encoder
                self.dropout = nn.Dropout(0.1)
                self.kind = nn.Linear(hidden, len(KINDS))
                self.act = nn.Linear(hidden, 1)

            def forward(self, input_ids, attention_mask):
                out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
                out = self.dropout(out)
                return self.kind(out), self.act(out).squeeze(-1)

        self.net = Net()
        self.device = config.device()
        self.net.to(self.device)

    def _batches(self, texts: list[str], batch_size: int):
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer(texts[i:i + batch_size], truncation=True, max_length=self.max_length, padding=True,
                                 return_tensors="pt")
            yield i, enc

    def fit(self, frame: pd.DataFrame, epochs: int = 3, batch_size: int = 32, lr: float = 4e-5,
            seed: int = config.SEED, log=None) -> "TwoHeadBert":
        torch, nn = _torch()
        torch.manual_seed(seed)
        texts = frame["model_text"].tolist()
        kind_y = torch.tensor([KINDS.index(k) if isinstance(k, str) else -100 for k in frame["kind"]])
        act_raw = frame["act"].to_numpy(dtype=float)
        act_y = torch.tensor(np.nan_to_num(act_raw, nan=0.0), dtype=torch.float32)
        act_mask = torch.tensor(~np.isnan(act_raw), dtype=torch.float32)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=0.01)
        steps = epochs * math.ceil(len(texts) / batch_size)
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / (0.1 * steps)) * max(0.0, (steps - s) / steps))
        ce, bce = nn.CrossEntropyLoss(ignore_index=-100), nn.BCEWithLogitsLoss(reduction="none")
        rng = np.random.default_rng(seed)
        self.net.train()
        step = 0
        for epoch in range(epochs):
            order = rng.permutation(len(texts))
            shuffled = [texts[i] for i in order]
            total, started = 0.0, time.time()
            for i, enc in self._batches(shuffled, batch_size):
                idx = order[i:i + batch_size]
                kind_logits, act_logits = self.net(enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device))
                loss = ce(kind_logits, kind_y[idx].to(self.device))
                mask = act_mask[idx].to(self.device)
                if mask.sum() > 0:
                    loss = loss + (bce(act_logits, act_y[idx].to(self.device)) * mask).sum() / mask.sum()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optimizer.step()
                schedule.step()
                total += float(loss)
                step += 1
            if log:
                log({"bert_train_loss": total / max(1, math.ceil(len(texts) / batch_size))}, step=epoch)
            print(f"    epoch {epoch + 1}/{epochs}: loss {total / math.ceil(len(texts) / batch_size):.4f} ({time.time() - started:.0f}s)")
        return self

    def predict(self, frame: pd.DataFrame, batch_size: int = 64) -> pd.DataFrame:
        torch, _ = _torch()
        self.net.eval()
        kinds, acts = [], []
        with torch.no_grad():
            for _, enc in self._batches(frame["model_text"].tolist(), batch_size):
                k, a = self.net(enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device))
                kinds.append(torch.softmax(k, -1).cpu().numpy())
                acts.append(torch.sigmoid(a).cpu().numpy())
        proba = np.concatenate(kinds)
        out = pd.DataFrame(proba, columns=[f"p_{c}" for c in KINDS], index=frame.index)
        out["kind_pred"] = np.array(KINDS)[proba.argmax(1)]
        out["p_act"] = np.concatenate(acts)
        return out

    def save(self, folder=None):
        torch, _ = _torch()
        folder = folder or config.MODELS / "mail" / "bert"
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), folder / "two_head.pt")
        self.tokenizer.save_pretrained(folder)
        (folder / "base.txt").write_text(self.name)
        return folder

    @classmethod
    def load(cls, folder=None) -> "TwoHeadBert":
        torch, _ = _torch()
        folder = folder or config.MODELS / "mail" / "bert"
        model = cls((folder / "base.txt").read_text().strip())
        model.net.load_state_dict(torch.load(folder / "two_head.pt", map_location=model.device))
        return model


# ---------------------------------------------------------------------------------------------
# The two together: probabilities averaged with a weight chosen on validation mail (never the test).


class Ensemble:
    def __init__(self, tfidf: "TfidfModel", bert: "TwoHeadBert", weight: float) -> None:
        self.tfidf, self.bert, self.weight = tfidf, bert, weight   # weight on TF-IDF; 1 - weight on DistilBERT

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        b = self.bert.predict(frame)
        if self.weight <= 0:
            return b
        t = self.tfidf.predict(frame)
        out = b.copy()
        for k in KINDS:
            out[f"p_{k}"] = self.weight * t.get(f"p_{k}", 0.0) + (1 - self.weight) * b[f"p_{k}"]
        out["kind_pred"] = np.array(KINDS)[out[[f"p_{k}" for k in KINDS]].to_numpy().argmax(1)]
        return out

    @classmethod
    def load(cls) -> "Ensemble":
        import json

        folder = config.MODELS / "mail"
        weight = json.loads((folder / "ensemble.json").read_text())["tfidf_weight"] if (folder / "ensemble.json").exists() else 0.0
        return cls(joblib.load(folder / "tfidf.joblib"), TwoHeadBert.load(), weight)
