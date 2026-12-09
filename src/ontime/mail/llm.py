"""A local LLM, asked the same questions zero-shot, for comparison with the fine-tuned models.

Qwen2.5-1.5B-Instruct runs on the laptop (Apple's GPU where present), so mail stays private. It gets
the four kinds defined in one line each and must answer in one word; for details, it must answer in
JSON. Accuracy, how often it answers in the format asked, and seconds per mail are recorded —
the trade-off a student project can actually measure: a model you fine-tune on your own decisions
against a general model you only prompt.
"""
from __future__ import annotations

import json
import re
import time

import numpy as np
import pandas as pd

from .. import config
from . import dates

LLM_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
KIND_PROMPT = ("You sort a college student's email into exactly one kind:\n"
               "event = something to attend at a specific time;\n"
               "task = something the student must do by a deadline;\n"
               "update = worth knowing, but no action and no time;\n"
               "ignore = promotions, newsletters, social-media notifications, ads.\n"
               "Answer with one word: event, task, update or ignore.")
DETAIL_PROMPT = ("Extract details from a college student's email. The email arrived on {received}. Reply with JSON only: "
                 '{{"date": "YYYY-MM-DD or null", "time": "HH:MM (24-hour) or null", "place": "the venue or null", '
                 '"course": "the course name or null"}}')


class LocalLLM:
    def __init__(self, name: str = LLM_NAME) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = config.device()
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        dtype = torch.float16 if self.device.type in ("mps", "cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(self.device)
        self.model.eval()

    def _ask(self, system: str, user: str, max_new_tokens: int, shots: list[tuple[str, str]] | None = None) -> str:
        messages = [{"role": "system", "content": system}]
        for question, answer in shots or []:
            messages += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        messages.append({"role": "user", "content": user})
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def kinds(self, frame: pd.DataFrame, examples: pd.DataFrame | None = None) -> pd.DataFrame:
        """Zero-shot, or few-shot with `examples` (training mail, never test mail) shown as worked turns."""
        shots = [(_mail(m), m["kind"]) for _, m in examples.iterrows()] if examples is not None else None
        rows = []
        for _, mail in frame.iterrows():
            started = time.time()
            answer = self._ask(KIND_PROMPT, _mail(mail), 4, shots)
            match = re.search(r"\b(event|task|update|ignore)\b", answer.lower())
            rows.append({"kind_pred": match.group(1) if match else "update", "well_formed": bool(match),
                         "seconds": time.time() - started})
        return pd.DataFrame(rows, index=frame.index)

    def details(self, frame: pd.DataFrame) -> list[dict]:
        found = []
        for _, mail in frame.iterrows():
            received = pd.Timestamp(mail["received_at"])
            answer = self._ask(DETAIL_PROMPT.format(received=received.strftime("%A, %d %B %Y")), _mail(mail), 80)
            fields = {"date": None, "time": None, "place": None, "course": None, "well_formed": False}
            match = re.search(r"\{.*\}", answer, re.S)
            if match:
                try:
                    raw = json.loads(match.group(0))
                    fields["well_formed"] = True
                    if raw.get("date") not in (None, "null", ""):
                        try:
                            fields["date"] = pd.Timestamp(raw["date"]).date()
                        except (ValueError, TypeError):
                            fields["date"] = dates.parse_date(str(raw["date"]), received.date())
                    if raw.get("time") not in (None, "null", ""):
                        fields["time"] = dates.parse_time(str(raw["time"])) or (str(raw["time"])[:5] if re.match(r"\d\d:\d\d", str(raw["time"])) else None)
                    fields["place"] = raw.get("place") if raw.get("place") not in (None, "null", "") else None
                    fields["course"] = raw.get("course") if raw.get("course") not in (None, "null", "") else None
                except json.JSONDecodeError:
                    pass
            found.append(fields)
        return found


def _mail(mail: pd.Series, limit: int = 1200) -> str:
    return f"From: {mail['sender_name']} <{mail['sender_address']}>\nSubject: {mail['subject']}\n\n{str(mail['body'])[:limit]}"


def shots(train: pd.DataFrame, per_kind: int = 3, seed: int = config.SEED) -> pd.DataFrame:
    """Worked examples for few-shot prompting: a few training mails of each kind, from different
    categories, in a fixed shuffled order."""
    picked = []
    for kind in ("event", "task", "update", "ignore"):
        part = train[train["kind"] == kind].drop_duplicates("category") if "category" in train else train[train["kind"] == kind]
        picked.append(part.sample(min(per_kind, len(part)), random_state=seed))
    out = pd.concat(picked).sample(frac=1, random_state=seed)
    out["body"] = out["body"].astype(str).str[:300]
    return out


def available() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache  # noqa: F401
        return True
    except ImportError:  # pragma: no cover
        return False


def seconds_per_mail(predictions: pd.DataFrame) -> float:
    return float(np.median(predictions["seconds"]))
