"""Ground stage: the grounding classifier (BERT). It maps the tactical directive
of the LLM and the CURRENT state (compact text) to one primitive of the
catalogue:

    P(a_t = a^(m) | directive, x_t) = softmax(W_c . BERT([CLS] directive [SEP] x_t) + b_c)

Only the directive enters (not the reasoning, which would be truncated at the
maximum length and push the directive out), together with the current state.
Whatever the LLM writes, the classifier always returns a valid primitive.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .actions import M, NAMES
from .paths import MODELS

BASE = MODELS / "bert-base-uncased"
MAXLEN = 96


class ActionClassifier:
    def __init__(self, path=BASE, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(path), num_labels=M, id2label=dict(enumerate(NAMES)), label2id={n: i for i, n in enumerate(NAMES)}
        ).to(self.device).eval()
        self.path = str(path)

    def _enc(self, directives, states):
        return self.tok(list(directives), list(states), truncation="only_second", max_length=MAXLEN,
                        padding=True, return_tensors="pt").to(self.device)

    @torch.no_grad()
    def proba(self, directives, states):
        if len(directives) == 0:
            return np.zeros((0, M))
        out = []
        for s in range(0, len(directives), 64):
            enc = self._enc(directives[s:s + 64], states[s:s + 64])
            out.append(torch.softmax(self.model(**enc).logits.float(), -1).cpu().numpy())
        return np.concatenate(out)

    def save(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path); self.tok.save_pretrained(path)

    def train(self, directives, states, labels, weights=None, epochs=3, lr=2e-5, bs=32,
              train_top=4, seed=0, val_frac=0.1, log=print):
        """Supervised fine-tuning with per-sample weights (normalised advantage)
        of the ``train_top`` upper encoder layers and the head (AdamW). Returns
        the validation accuracy."""
        torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
        n = len(labels)
        w = np.ones(n) if weights is None else np.asarray(weights, float)
        idx = np.random.permutation(n)
        nv = int(n * val_frac)
        val, tr = idx[:nv], idx[nv:]
        enc_layers = self.model.bert.encoder.layer
        for p in self.model.bert.parameters():
            p.requires_grad = False
        for layer in enc_layers[len(enc_layers) - train_top:]:
            for p in layer.parameters():
                p.requires_grad = True
        for p in self.model.bert.pooler.parameters():
            p.requires_grad = True
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        steps = epochs * math.ceil(len(tr) / bs)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, 0.1 * steps)) * max(0.0, 1 - s / steps))
        D, S, Y = np.asarray(directives, object), np.asarray(states, object), np.asarray(labels)
        self.model.train()
        for ep in range(epochs):
            np.random.shuffle(tr)
            tot = 0.0
            for b in range(0, len(tr), bs):
                ii = tr[b:b + bs]
                enc = self._enc(D[ii], S[ii])
                logits = self.model(**enc).logits
                loss_i = torch.nn.functional.cross_entropy(logits, torch.as_tensor(Y[ii], device=self.device), reduction="none")
                wi = torch.as_tensor(w[ii], dtype=torch.float32, device=self.device)
                loss = (loss_i * wi).sum() / wi.sum().clamp_min(1e-6)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
                tot += float(loss) * len(ii)
            acc = self.accuracy(D[val], S[val], Y[val]) if nv else float("nan")
            log(f"  classifier epoch {ep + 1}/{epochs}: loss {tot / max(len(tr), 1):.4f}, val accuracy {acc:.3f}")
        self.model.eval()
        return acc

    def accuracy(self, D, S, Y):
        if len(Y) == 0:
            return float("nan")
        p = self.proba(list(D), list(S))
        return float((p.argmax(1) == np.asarray(Y)).mean())
