"""Explicit download/training step. Run in the isolated v2 environment, never at app import."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import random
import shutil
import tempfile
from pathlib import Path

from .corpus import MODELS
from .neural import IDS
from .training import OUT

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

PINNED_REVISIONS: dict[str, str] = {
    "intent": "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089",
}
INTENT_LABELS: list[str] = ["economic", "legal", "mixed"]
PORTABLE_PREFIXES: tuple[str, ...] = ("classifier.", "roberta.encoder.layer.11.")
ALLOWED_REPO_FILES: frozenset[str] = frozenset(
    {
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "sentencepiece.bpe.model",
        "spm.model",
        "vocab.txt",
        "merges.txt",
        "model.safetensors",
    }
)


def _download_large_file_parallel(url: str, dest: Path, expected_size: int, expected_sha256: str | None) -> None:
    import httpx

    with httpx.Client(follow_redirects=True, timeout=45.0) as client:
        head = client.head(url)
        head.raise_for_status()
        cdn_url = str(head.url)
        total_bytes = int(head.headers.get("content-length") or expected_size)

    chunk_size = 8 * 1024 * 1024
    ranges = [
        (idx, start, min(start + chunk_size - 1, total_bytes - 1))
        for idx, start in enumerate(range(0, total_bytes, chunk_size))
    ]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as handle:
        handle.truncate(total_bytes)

    def fetch_and_write(item: tuple[int, int, int]) -> int:
        idx, start_b, end_b = item
        for attempt in range(4):
            try:
                with httpx.Client(timeout=60.0) as c:
                    resp = c.get(cdn_url, headers={"Range": f"bytes={start_b}-{end_b}"})
                    resp.raise_for_status()
                    payload = resp.content
                if len(payload) != (end_b - start_b + 1):
                    raise IOError(f"Short read on chunk {idx}")
                with dest.open("r+b") as writer:
                    writer.seek(start_b)
                    writer.write(payload)
                return len(payload)
            except Exception:
                if attempt == 3:
                    raise
        return 0

    downloaded = 0
    with ThreadPoolExecutor(max_workers=10) as pool:
        for got in pool.map(fetch_and_write, ranges):
            downloaded += got
            if downloaded % (64 * 1024 * 1024) < chunk_size or downloaded == total_bytes:
                print(f"  {dest.name}: {downloaded / (1024 * 1024):.1f} / {total_bytes / (1024 * 1024):.1f} MiB", flush=True)

    if expected_sha256:
        with dest.open("rb") as reader:
            actual_sha = hashlib.file_digest(reader, "sha256").hexdigest()
        if actual_sha != expected_sha256:
            dest.unlink(missing_ok=True)
            raise ValueError(f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual_sha}")


def prefetch_hf_snapshot(repo_id: str, revision: str | None, cache_dir: Path) -> tuple[Path, str]:
    """Download required tokenizer/config/safetensors files bypassing hf_xet 16 MiB stalls."""
    from huggingface_hub import HfApi, hf_hub_download

    if (cache_dir / "config.json").is_file() and (cache_dir / "model.safetensors").is_file():
        meta_rev = (cache_dir / ".commit_hash").read_text(encoding="utf-8").strip() if (cache_dir / ".commit_hash").is_file() else (revision or "")
        return cache_dir, meta_rev

    api = HfApi()
    info = api.model_info(repo_id, revision=revision, files_metadata=True)
    commit_sha = info.sha
    cache_dir.mkdir(parents=True, exist_ok=True)

    for sibling in info.siblings or []:
        fname = sibling.rfilename
        if fname not in ALLOWED_REPO_FILES:
            continue
        target_file = cache_dir / fname
        size_b = int(sibling.size or 0)
        lfs_sha = sibling.lfs.sha256 if sibling.lfs else None
        if target_file.is_file() and (size_b == 0 or target_file.stat().st_size == size_b):
            continue
        if size_b >= 8 * 1024 * 1024:
            url = f"https://huggingface.co/{repo_id}/resolve/{commit_sha}/{fname}"
            print(f"Downloading {repo_id}/{fname} ({size_b / (1024 * 1024):.1f} MiB) via 10-stream HTTPS...", flush=True)
            _download_large_file_parallel(url, target_file, size_b, lfs_sha)
        else:
            hf_hub_download(repo_id=repo_id, filename=fname, revision=commit_sha, local_dir=str(cache_dir))

    (cache_dir / ".commit_hash").write_text(commit_sha, encoding="utf-8")
    return cache_dir, commit_sha


def load_rows(key: str, split: str) -> list[dict]:
    return [json.loads(s) for s in (OUT / key / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]


def fit(key: str, model, tokenizer, epochs: int) -> list[dict]:
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits, cross_entropy

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)
    # Freeze lower layers so a 16 GB machine trains only the classification head and top encoder layer.
    for param in model.base_model.parameters():
        param.requires_grad_(False)
    for param in model.base_model.encoder.layer[-1].parameters():
        param.requires_grad_(True)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=3e-5)
    labels = {name.lower(): i for i, name in model.config.id2label.items()}
    train, valid = load_rows(key, "train"), load_rows(key, "val")
    if key != "rank" and not {r["label"] for r in train}.issubset(labels):
        raise ValueError(f"Check label mapping for {key}: {labels}")
    rng = random.Random(42)
    history: list[dict] = []
    for epoch in range(epochs):
        rng.shuffle(train)
        for rows, learning in ((train, True), (valid, False)):
            model.train(learning)
            correct = 0
            for start in range(0, len(rows), 4):
                batch = rows[start : start + 4]
                toks = tokenizer(
                    [x["a"] for x in batch],
                    [x["b"] for x in batch] if "b" in batch[0] else None,
                    padding=True,
                    truncation=True,
                    max_length=192,
                    return_tensors="pt",
                ).to(device)
                with torch.set_grad_enabled(learning):
                    logits = model(**toks).logits
                    if key == "rank":
                        y = torch.tensor([x["label"] for x in batch], device=device, dtype=torch.float)
                        loss = binary_cross_entropy_with_logits(logits[:, 0], y)
                        prediction = logits[:, 0] > 0
                    else:
                        y = torch.tensor([labels[x["label"]] for x in batch], device=device)
                        loss = cross_entropy(logits, y)
                        prediction = logits.argmax(1)
                    if learning:
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    correct += int((prediction == y).sum().item())
            if not learning:
                history.append({"epoch": epoch + 1, "validation_correct": correct, "n": len(rows)})
                print(key, history[-1], flush=True)
    return history


def export_portable_intent(model_dir: Path, portable_dir: Path | None = None) -> Path:
    """Save the 20 trainable XLM-R tensors, config.json, and READY metadata matching the Colab portable format."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    destination = portable_dir or (MODELS / "intent-portable")
    destination.mkdir(parents=True, exist_ok=True)
    with safe_open(str(model_dir / "model.safetensors"), framework="pt", device="cpu") as reader:
        trainable = {
            tensor_name: reader.get_tensor(tensor_name).clone()
            for tensor_name in reader.keys()
            if tensor_name.startswith(PORTABLE_PREFIXES)
        }
    if len(trainable) != 20:
        raise ValueError(f"Expected 20 trainable XLM-R tensors, found {len(trainable)}")
    save_file(trainable, str(destination / "intent-trainable.safetensors"))
    for filename in ("config.json", "READY"):
        shutil.copy2(model_dir / filename, destination / filename)
    return destination


def reconstruct_intent(
    trainable_path: Path,
    target_dir: Path | None = None,
    revision: str | None = None,
) -> Path:
    """Reconstruct complete XLM-R intent classifier from base model revision and 20 saved trainable tensors."""
    from safetensors import safe_open
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    destination = target_dir or (MODELS / "intent")
    ready_file = trainable_path.parent / "READY"
    ready_meta = json.loads(ready_file.read_text(encoding="utf-8")) if ready_file.is_file() else {}
    resolved_revision = revision or ready_meta.get("revision") or PINNED_REVISIONS["intent"]
    src = IDS["intent"]
    base_cache, commit_sha = prefetch_hf_snapshot(src, resolved_revision, MODELS / ".base-cache" / "intent")

    tok = AutoTokenizer.from_pretrained(base_cache, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_cache,
        local_files_only=True,
        trust_remote_code=False,
        num_labels=len(INTENT_LABELS),
        id2label=dict(enumerate(INTENT_LABELS)),
        label2id={name: i for i, name in enumerate(INTENT_LABELS)},
    )
    with safe_open(str(trainable_path), framework="pt", device="cpu") as reader:
        saved_tensors = {name: reader.get_tensor(name) for name in reader.keys()}
    if len(saved_tensors) != 20 or not all(k.startswith(PORTABLE_PREFIXES) for k in saved_tensors):
        raise ValueError(f"Unexpected tensor keys in {trainable_path}")

    state = model.state_dict()
    for name, tensor in saved_tensors.items():
        if name not in state or state[name].shape != tensor.shape:
            raise ValueError(f"Incompatible tensor {name} for revision {resolved_revision}")
        state[name] = tensor
    model.load_state_dict(state, strict=True)

    MODELS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MODELS) as tmp:
        stage = Path(tmp) / "checkpoint"
        model.cpu().save_pretrained(stage, safe_serialization=True)
        tok.save_pretrained(stage)
        meta = {
            **ready_meta,
            "base": src,
            "revision": resolved_revision,
            "reconstructed_from": str(trainable_path.name),
        }
        (stage / "READY").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if destination.exists():
            shutil.rmtree(destination)
        stage.rename(destination)
    return destination


def install(key: str, tune: bool = False, revision: str | None = None) -> None:
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(42)
    target = MODELS / (key + "-candidate" if tune and key != "intent" else key)
    if (target / "READY").is_file():
        print(target, "already installed")
        return
    if target.exists():
        raise FileExistsError(f"Review partial local directory first: {target}")
    kwargs = {}
    if key == "intent":
        kwargs = {
            "num_labels": len(INTENT_LABELS),
            "id2label": dict(enumerate(INTENT_LABELS)),
            "label2id": {name: i for i, name in enumerate(INTENT_LABELS)},
        }
    src = IDS[key]
    resolved_revision = revision or PINNED_REVISIONS.get(key)
    base_cache, commit_sha = prefetch_hf_snapshot(src, resolved_revision, MODELS / ".base-cache" / key)
    tok = AutoTokenizer.from_pretrained(base_cache, local_files_only=True, trust_remote_code=False)
    cls = AutoModel if key == "e5" else AutoModelForSequenceClassification
    model = cls.from_pretrained(base_cache, local_files_only=True, trust_remote_code=False, **kwargs)
    history = []
    if key == "intent" or tune:
        history = fit(key, model, tok, epochs=4 if key == "intent" else 1)
    MODELS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MODELS) as d:
        stage = Path(d) / "checkpoint"
        model.cpu().save_pretrained(stage, safe_serialization=True)
        tok.save_pretrained(stage)
        (stage / "READY").write_text(
            json.dumps(
                {
                    "base": src,
                    "revision": commit_sha or resolved_revision or getattr(model.config, "_commit_hash", None),
                    "pilot_metrics": history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        stage.rename(target)
    if key != "intent":
        shutil.rmtree(MODELS / ".base-cache" / key, ignore_errors=True)
    if key == "intent" and not tune:
        export_portable_intent(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=list(IDS))
    parser.add_argument("--tune", action="store_true", help="Create a separate rank or NLI development candidate")
    parser.add_argument("--revision", help="Optional Hugging Face base model commit revision")
    parser.add_argument("--reconstruct", type=Path, help="Reconstruct intent model from 20-tensor portable safetensors")
    opts = parser.parse_args()
    if opts.reconstruct:
        if opts.model != "intent":
            parser.error("--reconstruct only applies to intent")
        print("Reconstructed", reconstruct_intent(opts.reconstruct, revision=opts.revision))
    else:
        if opts.tune and opts.model not in ("rank", "nli"):
            parser.error("Fine-tuning option only applies to rank and nli")
        install(opts.model, opts.tune, opts.revision)
