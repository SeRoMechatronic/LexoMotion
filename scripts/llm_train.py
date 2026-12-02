#!/usr/bin/env python3
"""Training path 2: LoRA fine-tuning of the reasoner (Qwen3.5-4B).

  sft   STaR: (prompt -> reasoning + directive) pairs from decisions with a
        positive advantage in successful episodes, plus rationalisations
        (Zelikman et al., 2022): for decisions with a negative advantage, the
        LLM explains the BEST counterfactual manoeuvre as if it had found it
        itself (the hint is not part of the training prompt).
  grpo  GRPO (Shao et al., 2024): for every critical state, G answers of the
        model itself are evaluated on COPIES of the simulator; group-relative
        advantage A_i = (R_i - mean) / (std + eps), clipped PPO-style objective
        per token and a KL penalty (k3 estimator) to the base model, no critic.
  merge Merge an adapter into the base weights (to serve it with vLLM without LoRA).

LoRA is applied only to the MLPs and to the full-attention layers of the
language model (Qwen3.5 is hybrid: 24 Gated DeltaNet layers + 8 attention
layers; vLLM serves LoRA on those).

    python scripts/llm_train.py --mode sft  --data runs/loop/r1/star.jsonl --out runs/loop/r1/lora_star
    python scripts/llm_train.py --mode grpo --data runs/loop/r1/grpo.jsonl --init runs/loop/r1/lora_star --out runs/loop/r1/lora_grpo
    python scripts/llm_train.py merge runs/loop/r2/lora_grpo models/merged_r2
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lexomotion.paths import MODELS  # noqa: E402

BASE = MODELS / "Qwen3.5-4B"
TARGET = r".*language_model\.layers\.\d+\.(mlp\.(gate_proj|up_proj|down_proj)|self_attn\.(q_proj|k_proj|v_proj|o_proj))"
END = "<|im_end|>"


def load(init=None, rank=16, alpha=32, trainable=True):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(BASE))
    model = AutoModelForImageTextToText.from_pretrained(str(BASE), dtype=torch.bfloat16, device_map={"": 0})
    model.config.use_cache = False
    if init:
        model = PeftModel.from_pretrained(model, init, is_trainable=trainable)
    else:
        cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.05, target_modules=TARGET, task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return tok, model


def encode(tok, messages, response, max_len=1800):
    p = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False, tokenize=False)
    pi = tok(p, add_special_tokens=False)["input_ids"]
    ri = tok(response + END, add_special_tokens=False)["input_ids"]
    ids = (pi + ri)[-max_len:]
    n_resp = min(len(ri), len(ids))
    return torch.tensor(ids), n_resp


def token_logps(model, ids, n_resp):
    """log p of every token of the answer (the last n_resp tokens)."""
    out = model(input_ids=ids[None].cuda()).logits[0, -n_resp - 1:-1].float()
    tgt = ids[-n_resp:].cuda()
    return torch.log_softmax(out, -1).gather(-1, tgt[:, None]).squeeze(-1)


def sft(a, tok, model, rows):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = a.epochs * math.ceil(len(rows) / a.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, 0.05 * steps)) * max(0.05, 1 - s / steps))
    model.train()
    k, tot, t0 = 0, 0.0, time.time()
    for ep in range(a.epochs):
        random.shuffle(rows)
        for i, r in enumerate(rows):
            ids, n = encode(tok, r["messages"], r["response"])
            loss = -token_logps(model, ids, n).mean() / a.accum
            loss.backward(); tot += float(loss) * a.accum
            if (i + 1) % a.accum == 0 or i == len(rows) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(); k += 1
                if k % 20 == 0:
                    print(f"  sft epoch {ep + 1} step {k}/{steps} nll {tot / (i + 1):.4f} ({time.time() - t0:.0f} s)", flush=True)
        print(f"sft epoch {ep + 1}: mean nll {tot / len(rows):.4f}", flush=True)
        tot = 0.0


def grpo(a, tok, model, groups):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    # log p of the old policy (the one that generated the answers) and of the reference (base, no adapter), no gradient
    model.eval()
    with torch.no_grad():
        for g in groups:
            g["_enc"] = [encode(tok, g["messages"], r) for r in g["responses"]]
            g["_old"] = [token_logps(model, ids, n).cpu() for ids, n in g["_enc"]]
            with model.disable_adapter():
                g["_ref"] = [token_logps(model, ids, n).cpu() for ids, n in g["_enc"]]
    model.train()
    t0 = time.time()
    stats = []
    for ep in range(a.epochs):
        random.shuffle(groups)
        for gi, g in enumerate(groups):
            G = len(g["responses"])
            for (ids, n), old, ref, adv in zip(g["_enc"], g["_old"], g["_ref"], g["adv"]):
                lp = token_logps(model, ids, n)
                ratio = torch.exp(lp - old.cuda())
                A_ = float(adv)
                pg = -torch.min(ratio * A_, torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * A_)
                kl = torch.exp(ref.cuda() - lp) - (ref.cuda() - lp) - 1          # k3
                loss = (pg + a.beta * kl).mean() / (G * a.accum)
                loss.backward()
                stats.append((float(pg.mean()), float(kl.mean())))
            if (gi + 1) % a.accum == 0 or gi == len(groups) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); opt.zero_grad()
            if (gi + 1) % 20 == 0:
                pg_, kl_ = zip(*stats[-20 * G:])
                print(f"  grpo epoch {ep + 1} group {gi + 1}/{len(groups)} pg {sum(pg_) / len(pg_):+.4f} kl {sum(kl_) / len(kl_):.4f} ({time.time() - t0:.0f} s)", flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["sft", "grpo"], required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--init", default=None, help="adapter to continue from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--beta", type=float, default=0.02, help="KL weight (GRPO)")
    ap.add_argument("--clip", type=float, default=0.2, help="ratio clip (GRPO)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    rows = [json.loads(l) for l in open(a.data)]
    tok, model = load(a.init, rank=a.rank, alpha=2 * a.rank)
    model.print_trainable_parameters()
    t = time.time()
    if a.mode == "sft":
        sft(a, tok, model, rows)
    else:
        grpo(a, tok, model, rows)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(a.out)
    json.dump(vars(a) | {"n_rows": len(rows), "seconds": time.time() - t}, open(Path(a.out) / "train_args.json", "w"), indent=1)
    print("adapter saved to", a.out, f"({time.time() - t:.0f} s)")


def merge(adapter, out):
    """Merge the LoRA adapter into the weights (to serve it with vLLM without LoRA)."""
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText
    import shutil
    base = AutoModelForImageTextToText.from_pretrained(str(BASE), dtype=torch.bfloat16, device_map={"": "cpu"})
    m = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    m.save_pretrained(out, safe_serialization=True)
    for f in BASE.iterdir():                      # tokenizer, chat template, preprocessor
        if f.suffix in (".json", ".jinja", ".txt") and not f.name.startswith("model") and f.name != "config.json":
            shutil.copy(f, Path(out) / f.name)
    print("merged model saved to", out)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "merge":
        merge(sys.argv[2], sys.argv[3])
    else:
        main()
