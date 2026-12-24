#!/usr/bin/env python3
"""Shared building blocks for the issue #9 numerics split (fixed-weight step, optimizer replay,
trajectories).

Everything is built from the trainer's own entry blocks -- init_distributed / build_retrieval_model /
build_optimizer / build_split_loaders / autocast_context -- and from the loss module's own
embedding_batch, so the objects and the code paths are the trainer's. FlagGems is activated through the
real integration (flagscale.train.utils.flaggems.enable_flaggems with flaggems_include), exactly as the
patched trainer does; the optimizer is the trainer's build_optimizer, so FLAGSCALE_ADAMW_FUSED and the
vendor guard decide stock vs fused exactly as in training. The implementation that actually ran is
recorded (optimizer_impl), because the string "auto" does not prove fused was taken.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import torch

ENV_KEYS = ("XMLIR_MATMUL_FAST_MODE", "XMLIR_MATMUL_FAST_TUNE", "KLX_USE_AUTOTUNE",
            "XMLIR_ENABLE_LINEAR_FC_FUSION", "XMLIR_ENABLE_XBLAS_ADDMM", "XMLIR_FC_AUTOTUNE_BOOL",
            "XMLIR_BMM_DISPATCH_VALUE", "FLAGSCALE_ADAMW_FUSED", "GEMS_VENDOR", "FLAGGEMS_INCLUDE",
            "XPU_EVENT_KL3_ENABLE", "PYDEPS",
            "FLAGSCALE_PINNED_H2D", "FLAGSCALE_FAST_ATTN_MASK",
            "FLAGSCALE_DEFER_LOSS_SYNC", "FLAGSCALE_STRICT_STATS")


def setup(flagscale_root: str, device: str = "cuda", flaggems_include: str | None = None, seed: int = 42):
    if flagscale_root not in sys.path:
        sys.path.insert(0, flagscale_root)
    os.environ.setdefault("FLAGSCALE_DEVICE", device)
    os.environ.setdefault("GEMS_VENDOR", "kunlunxin")
    from omegaconf import OmegaConf
    from flagscale.train.train_retrieval import init_distributed

    _rank, _world, dev, platform = init_distributed(OmegaConf.create({"device_type": device}))
    gems_enabled, include = False, None
    if flaggems_include:
        include = [s.strip() for s in flaggems_include.split(",") if s.strip()]
        from flagscale.train.utils.flaggems import enable_flaggems

        gems_enabled = enable_flaggems(OmegaConf.create(
            {"use_flaggems": True, "flaggems_include": include, "flaggems_required": True}), dev, platform)
    torch.manual_seed(seed)
    return dev, platform, gems_enabled


def build(conf_path: str, dev, max_samples: int | None = None) -> dict:
    from omegaconf import OmegaConf
    from flagscale.models.retrieval import build_retrieval_model
    from flagscale.train.datasets.retrieval import build_split_loaders
    from flagscale.train.train_retrieval import build_optimizer

    cfg = OmegaConf.load(conf_path)
    if max_samples:
        cfg.data.max_samples = int(max_samples)
    model, processor = build_retrieval_model(str(cfg.model.model_type), cfg.model, dev)
    model.train()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    optimizer = build_optimizer(cfg.optimizer, [p for _, p in named], allow_adafactor=False)
    loaders = build_split_loaders(str(cfg.task), cfg.data, int(cfg.batch_size), pin_memory=True, seed=42)
    return {"cfg": cfg, "model": model, "processor": processor, "named": named,
            "optimizer": optimizer, "loaders": loaders}


def optimizer_impl(optimizer) -> dict:
    group = optimizer.param_groups[0]
    return {"type": type(optimizer).__name__, "fused": bool(group.get("fused", False)),
            "foreach": str(group.get("foreach", "default")), "param_groups": len(optimizer.param_groups),
            "lr": group["lr"], "weight_decay": group["weight_decay"], "betas": list(group["betas"]), "eps": group["eps"]}


def env_snapshot() -> dict:
    return {k: os.environ.get(k) for k in ENV_KEYS}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def flaggems_actual() -> dict:
    """Record the flag_gems module that Python actually imported.

    ``--flaggems-root`` only feeds ``source_hashes``; it does not change
    ``sys.path``.  This function closes that gap so a result file cannot claim
    the fixed tree while the process imported site-packages (or vice versa).
    """
    try:
        import flag_gems
    except Exception:
        return {}
    path = os.path.realpath(flag_gems.__file__)
    gelu = os.path.join(os.path.dirname(path), "runtime/backend/_kunlunxin/ops/gelu.py")
    return {"module": path,
            "gelu_sha256": sha256_file(gelu) if os.path.exists(gelu) else None}


def source_hashes(flagscale_root: str, flaggems_root: str | None) -> dict:
    files = ["flagscale/train/train_retrieval.py", "flagscale/train/utils/flaggems.py",
             "flagscale/train/losses/retrieval.py", "flagscale/train/datasets/retrieval.py",
             "flagscale/models/retrieval/bge_m3.py", "flagscale/models/retrieval/transformer_encoder.py"]
    out = {"flagscale": {f: sha256_file(os.path.join(flagscale_root, f)) for f in files}}
    if flaggems_root:
        gelu = os.path.join(flaggems_root, "flag_gems/runtime/backend/_kunlunxin/ops/gelu.py")
        if os.path.exists(gelu):
            out["flaggems_gelu"] = sha256_file(gelu)
    return out


def tokenized_fingerprint(model, texts_by_key: dict) -> dict:
    """Tokenize each field exactly as embedding_batch does and hash ids / mask; padded length per field.

    This covers what the forward actually consumes (token ids, attention mask, order, padded length),
    not only the raw text batch.
    """
    from flagscale.models.retrieval import unwrap_model

    base = unwrap_model(model)
    rec = {}
    for key, texts in texts_by_key.items():
        feats = base.prepare_embedding_inputs(list(texts))
        h = hashlib.sha256()
        for k in sorted(feats):
            v = feats[k]
            h.update(k.encode())
            if torch.is_tensor(v):
                h.update(v.contiguous().cpu().view(torch.uint8).numpy().tobytes())
            else:
                h.update(json.dumps(v).encode())
        ids = feats["input_ids"]
        rec[key] = {"tokens_sha16": h.hexdigest()[:16], "padded_length": int(ids.shape[1]),
                    "rows": int(ids.shape[0]),
                    "non_pad_tokens": int(feats["attention_mask"].sum().item()) if "attention_mask" in feats else None}
    return rec


def batch_fingerprint(model, batch: dict) -> dict:
    texts = {k: list(v) for k, v in batch.items()}
    h = hashlib.sha256()
    for k in sorted(texts):
        h.update(k.encode())
        h.update(json.dumps(texts[k], ensure_ascii=False).encode())
    rec = tokenized_fingerprint(model, texts)
    rec["texts_sha16"] = h.hexdigest()[:16]
    return rec


def forward_with_capture(model, batch: dict, dev, temperature: float):
    """The loss module's embedding_loss, step by step, keeping the embeddings and logits.

    Uses the module's own embedding_batch (prepare_embedding_inputs -> model forward -> normalize),
    so the forward path is the trainer's; only the bookkeeping is added.
    """
    from flagscale.train.losses.retrieval import embedding_batch

    anchors = embedding_batch(model, batch["anchor"], dev)
    positives = embedding_batch(model, batch["positive"], dev)
    negative_keys = sorted(key for key in batch if key.startswith("negative"))
    negatives = [embedding_batch(model, batch[key], dev) for key in negative_keys]
    if negatives:
        grouped = torch.stack([positives, *negatives], dim=1).reshape(anchors.shape[0] * (1 + len(negatives)), -1)
        logits = anchors @ grouped.T / temperature
        labels = torch.arange(anchors.shape[0], device=dev) * (1 + len(negatives))
    else:
        candidates = positives
        logits = anchors @ candidates.T / temperature
        labels = torch.arange(anchors.shape[0], device=dev)
    import torch.nn.functional as F
    loss = F.cross_entropy(logits, labels)
    return {"loss": loss, "logits": logits, "anchors": anchors, "positives": positives,
            "negatives": negatives, "negative_keys": negative_keys}


def grads_to_cpu(named, clone: bool = True) -> dict:
    out = {}
    for n, p in named:
        out[n] = p.grad.detach().to("cpu", copy=True) if p.grad is not None else None
    return out


def tensor_stats(t: torch.Tensor) -> dict:
    f = t.float()
    return {"numel": t.numel(), "norm": float(f.norm()), "max_abs": float(f.abs().max()) if t.numel() else 0.0,
            "nonfinite": int((~torch.isfinite(f)).sum())}
