#!/usr/bin/env python3
"""Download the models and the released artifacts of LexoMotion.

    python scripts/download.py                # base models + final system (enough to run everything)
    python scripts/download.py --merge        # ... and merge the final LoRA adapter into models/merged_r2
    python scripts/download.py --all          # everything: ablation checkpoints, loop data, raw results, demos

Base models (Hugging Face, pinned to the revisions used in the paper) go to
``models/``; the release archives unpack into the repository with their own
paths (``runs/...``, ``results/...``). Every archive is checked against the
SHA-256 in scripts/release_manifest.json before it is unpacked.

Groups of release archives (see scripts/release_manifest.json):
    final       final classifier, final LoRA adapter (round 2) and PPO policy
    ablations   seed classifier and every intermediate checkpoint of the loop
    loop        data of the loop: collected tuples, advantages, STaR and GRPO sets
    results     raw results of every evaluation: decision tuples and trajectories
    demos       Isaac Sim demonstration episodes: decisions, frames and videos
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lexomotion.paths import MODELS  # noqa: E402

MANIFEST = json.load(open(ROOT / "scripts" / "release_manifest.json"))
HF_MODELS = {
    # local folder: (Hugging Face repository, revision, files to skip)
    "Qwen3.5-4B": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", []),
    "bert-base-uncased": ("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594",
                          ["coreml/*", "*.h5", "*.msgpack", "*.bin", "*.onnx", "rust_model.ot", "model.safetensors.index.json"]),
    "all-MiniLM-L6-v2": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
                         ["onnx/*", "openvino/*", "*.h5", "*.bin", "*.ot", "train_script.py", "data_config.json.bak"]),
}


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def download_hf():
    from huggingface_hub import snapshot_download
    for name, (repo, rev, skip) in HF_MODELS.items():
        dst = MODELS / name
        print(f"[hf] {repo}@{rev[:10]} -> {dst}")
        snapshot_download(repo_id=repo, revision=rev, local_dir=dst, ignore_patterns=skip)


def fetch_asset(name, dst):
    """Download one release asset: public URL first, then the GitHub CLI (private repository)."""
    url = f"https://github.com/{MANIFEST['repo']}/releases/download/{MANIFEST['tag']}/{name}"
    try:
        with urllib.request.urlopen(url) as r, open(dst, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 22)
        return
    except urllib.error.HTTPError as e:
        if e.code != 404 or not shutil.which("gh"):
            raise
    subprocess.run(["gh", "release", "download", MANIFEST["tag"], "--repo", MANIFEST["repo"], "--pattern", name,
                    "--dir", str(dst.parent), "--clobber"], check=True)


def download_group(group, cache):
    for a in [a for a in MANIFEST["assets"] if a["group"] == group]:
        marker = ROOT / ".downloaded" / a["name"]
        if marker.exists():
            print(f"[release] {a['name']} already unpacked")
            continue
        dst = cache / a["name"]
        if not (dst.exists() and dst.stat().st_size == a["size"]):
            print(f"[release] {a['name']} ({a['size'] / 1e6:.0f} MB)")
            fetch_asset(a["name"], dst)
        if sha256(dst) != a["sha256"]:
            sys.exit(f"checksum mismatch for {dst}; delete it and try again")
        with tarfile.open(dst) as t:
            t.extractall(ROOT, filter="data")
        marker.parent.mkdir(exist_ok=True); marker.write_text(a["sha256"] + "\n")
        dst.unlink()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", nargs="+", default=["final"], choices=sorted({a["group"] for a in MANIFEST["assets"]}),
                    help="release archives to download (default: final)")
    ap.add_argument("--all", action="store_true", help="every group")
    ap.add_argument("--no-hf", action="store_true", help="skip the base models from Hugging Face")
    ap.add_argument("--merge", action="store_true", help="merge the final adapter into models/merged_r2 (CPU, ~9 GB)")
    a = ap.parse_args()
    groups = sorted({x["group"] for x in MANIFEST["assets"]}) if a.all else a.groups
    if not a.no_hf:
        download_hf()
    cache = ROOT / ".downloaded" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    for g in groups:
        download_group(g, cache)
    if a.merge:
        out = MODELS / "merged_r2"
        if (out / "config.json").exists():
            print(f"[merge] {out} already exists")
        else:
            subprocess.run([sys.executable, str(ROOT / "scripts" / "llm_train.py"), "merge",
                            str(ROOT / "runs" / "loop" / "r2" / "lora_grpo"), str(out)], check=True)
    print("done")


if __name__ == "__main__":
    main()
