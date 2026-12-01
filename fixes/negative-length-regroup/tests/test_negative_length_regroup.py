#!/usr/bin/env python3
"""Regression tests for opt-in negative token-length regrouping."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

import torch
from torch import nn


FIX_DIR = Path(__file__).resolve().parents[1]
SOURCE = FIX_DIR / "src" / "flagscale" / "train" / "losses" / "retrieval.py"


def load_loss_module():
    target = os.environ.get("FLAGSCALE_TREE")
    if target:
        sys.path.insert(0, target)
        return importlib.import_module("flagscale.train.losses.retrieval")

    fake_model_package = ModuleType("flagscale.models.retrieval")
    fake_model_package.unwrap_model = lambda model: model
    sys.modules["flagscale"] = ModuleType("flagscale")
    sys.modules["flagscale.models"] = ModuleType("flagscale.models")
    sys.modules["flagscale.models.retrieval"] = fake_model_package
    spec = importlib.util.spec_from_file_location(
        "flagscale.train.losses.retrieval", SOURCE
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class RecordedTokenEncoder(nn.Module):
    """Token-dependent trainable encoder whose output ignores padding width."""

    def __init__(self) -> None:
        super().__init__()
        self.prepare_calls = 0
        self.forward_shapes: list[tuple[int, int, int]] = []
        self.forward_features: list[dict[str, torch.Tensor]] = []
        self.token_embedding = nn.Embedding(32, 4)
        self.position_embedding = nn.Embedding(16, 4)
        self.projection = nn.Linear(4, 4, bias=False)
        self.tokens = [
            "a",
            "p",
            "n1",
            "n2",
            "n3",
            "n4",
            "n5",
            "n6",
            "n7",
            "n8",
            "n9",
            "n10",
            "n11",
            "n12",
        ]
        self.token_to_id = {token: index for index, token in enumerate(self.tokens)}

    def prepare_embedding_inputs(self, inputs: list[str]) -> dict[str, torch.Tensor]:
        self.prepare_calls += 1
        token_rows = [
            [self.token_to_id[token] for token in text.split()] for text in inputs
        ]
        width = max(len(tokens) for tokens in token_rows)
        input_ids = torch.full((len(inputs), width), self.token_to_id["p"])
        attention_mask = torch.zeros(len(inputs), width, dtype=torch.long)
        for row_index, tokens in enumerate(token_rows):
            input_ids[row_index, : len(tokens)] = torch.tensor(tokens)
            attention_mask[row_index, : len(tokens)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def forward(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        input_ids = features["input_ids"]
        attention_mask = features["attention_mask"]
        batch_size, width = attention_mask.shape
        self.forward_shapes.append(
            (batch_size, width, int(attention_mask.sum().item()))
        )
        positions = torch.arange(width).unsqueeze(0).expand(batch_size, -1)
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)
        pooled = (hidden * attention_mask.unsqueeze(-1)).sum(dim=1)
        pooled = pooled / attention_mask.sum(dim=1, keepdim=True)
        return {"sentence_embedding": self.projection(pooled)}


class NegativeSwapEncoder(RecordedTokenEncoder):
    """Swap only the first two embeddings of an all-negative forward call."""

    def forward(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        output = super().forward(features)
        mask = features["attention_mask"]
        negative_token_ids = {
            self.token_to_id[token]
            for token in self.tokens
            if token.startswith("n")
        }
        first_tokens = [
            int(row[mask_row.bool()][0])
            for row, mask_row in zip(
                features["input_ids"], mask, strict=True
            )
        ]
        if (
            len(first_tokens) == 3
            and first_tokens[0] == self.token_to_id["n1"]
            and first_tokens[1] == self.token_to_id["n2"]
            and first_tokens[2] == self.token_to_id["n1"]
        ):
            embeddings = output["sentence_embedding"].clone()
            embeddings[[0, 1]] = embeddings[[1, 0]]
            output["sentence_embedding"] = embeddings
        return output


class LeftPaddedEncoder(RecordedTokenEncoder):
    """Return left-padded layouts that the crop fast path must reject."""

    def prepare_embedding_inputs(self, inputs: list[str]) -> dict[str, torch.Tensor]:
        self.prepare_calls += 1
        token_rows = [
            [self.token_to_id[token] for token in text.split()] for text in inputs
        ]
        width = max(len(tokens) for tokens in token_rows)
        input_ids = torch.full((len(inputs), width), self.token_to_id["p"])
        attention_mask = torch.zeros(len(inputs), width, dtype=torch.long)
        for row_index, tokens in enumerate(token_rows):
            start = width - len(tokens)
            input_ids[row_index, start:] = torch.tensor(tokens)
            attention_mask[row_index, start:] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def forward(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        self.forward_features.append(
            {key: value.clone() for key, value in features.items()}
        )
        return super().forward(features)


class MaskOverrideEncoder(RecordedTokenEncoder):
    """Replace the tokenizer mask with a layout the fast path must reject."""

    def __init__(self, mask: torch.Tensor) -> None:
        super().__init__()
        self.override_mask = mask.clone()

    def prepare_embedding_inputs(self, inputs: list[str]) -> dict[str, torch.Tensor]:
        if self.override_mask.ndim == 2 and self.override_mask.shape[1] == 0:
            return {
                "input_ids": torch.empty((len(inputs), 0), dtype=torch.long),
                "attention_mask": torch.empty((len(inputs), 0), dtype=torch.long),
            }
        features = super().prepare_embedding_inputs(inputs)
        features["attention_mask"] = features["attention_mask"].to(
            dtype=self.override_mask.dtype
        )
        mask = torch.zeros_like(features["attention_mask"])
        mask[:, : self.override_mask.shape[1]] = self.override_mask
        features["attention_mask"] = mask
        return features


def make_batch() -> dict[str, list[str]]:
    return {
        "anchor": ["a a a a", "a " * 9, "a a"],
        "positive": ["p " * 5, "p " * 3, "p " * 8],
        "negative_1": ["n1 " * 12, "n1", "n1 " * 7],
        "negative_2": ["n1 n1", "n2 " * 11, "n2 " * 4],
    }


def set_mode(value: str | None) -> None:
    os.environ.pop("FLAGSCALE_NEGATIVE_LENGTH_REGROUP", None)
    if value is not None:
        os.environ["FLAGSCALE_NEGATIVE_LENGTH_REGROUP"] = value


def expected_embeddings(
    loss_module, model: RecordedTokenEncoder, batch: dict[str, list[str]]
) -> torch.Tensor:
    negative_keys = sorted(key for key in batch if key.startswith("negative"))
    texts = [text for key in negative_keys for text in batch[key]]
    embeddings = []
    for text in texts:
        features = model.prepare_embedding_inputs([text])
        embeddings.append(
            loss_module._embedding_from_prepared(
                model, features, torch.device("cpu")
            )
        )
    return torch.cat(embeddings, dim=0)


def production_logits_for(
    loss_module,
    model: RecordedTokenEncoder,
    batch: dict[str, list[str]],
    use_candidate_path: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = torch.device("cpu")
    with torch.no_grad():
        anchors = loss_module.embedding_batch(model, batch["anchor"], device)
        positives = loss_module.embedding_batch(model, batch["positive"], device)
        negative_keys = sorted(key for key in batch if key.startswith("negative"))
        if use_candidate_path:
            negatives = loss_module._negative_length_regroup_embeddings(
                model, batch, device, negative_keys
            )
        else:
            negatives = [
                loss_module.embedding_batch(model, batch[key], device)
                for key in negative_keys
            ]
        grouped = torch.stack([positives, *negatives], dim=1).reshape(
            anchors.shape[0] * (1 + len(negatives)), -1
        )
        logits = anchors @ grouped.T / 0.05
        labels = torch.arange(
            anchors.shape[0], device=device
        ) * (1 + len(negatives))
        return logits, labels


def capture_embedding_loss(loss_module, model, batch, device, temperature):
    import torch.nn.functional as F

    captured = []
    original_cross_entropy = F.cross_entropy

    def captured_cross_entropy(input, target, *args, **kwargs):
        captured.append(
            {
                "logits": input.detach().clone(),
                "labels": target.detach().clone(),
            }
        )
        return original_cross_entropy(input, target, *args, **kwargs)

    loss_module.F.cross_entropy = captured_cross_entropy
    try:
        loss = loss_module.embedding_loss(model, batch, device, temperature)
    finally:
        loss_module.F.cross_entropy = original_cross_entropy
    if len(captured) != 1:
        raise RuntimeError(f"expected one cross_entropy call, got {len(captured)}")
    return loss, captured[0]


def valid_token_ids(features: dict[str, torch.Tensor]) -> list[list[int]]:
    return [
        row[mask_row.bool()].tolist()
        for row, mask_row in zip(
            features["input_ids"], features["attention_mask"], strict=True
        )
    ]


def total_positions(model: RecordedTokenEncoder) -> int:
    return sum(batch_size * width for batch_size, width, _ in model.forward_shapes)


def copy_state(source: nn.Module, target: nn.Module) -> None:
    target.load_state_dict(source.state_dict())


def main() -> int:
    if not SOURCE.exists():
        print(f"FAIL: source snapshot missing: {SOURCE}")
        return 1

    loss_module = load_loss_module()
    batch = make_batch()
    device = torch.device("cpu")

    legacy_model = RecordedTokenEncoder().eval()
    candidate_model = RecordedTokenEncoder().eval()
    negative_swap_model = NegativeSwapEncoder().eval()
    left_model = LeftPaddedEncoder().eval()
    left_legacy_model = LeftPaddedEncoder().eval()
    copy_state(legacy_model, candidate_model)
    copy_state(legacy_model, negative_swap_model)
    copy_state(legacy_model, left_model)
    copy_state(legacy_model, left_legacy_model)

    set_mode(None)
    legacy_loss, legacy_cross_entropy = capture_embedding_loss(
        loss_module, legacy_model, batch, device, 0.05
    )
    legacy_loss.backward()
    legacy_grads = [parameter.grad for parameter in legacy_model.parameters()]
    legacy_model.forward_shapes.clear()
    legacy_negative_embeddings = torch.cat(
        [
            loss_module.embedding_batch(legacy_model, batch[key], device)
            for key in ("negative_1", "negative_2")
        ],
        dim=0,
    )
    legacy_positions = total_positions(legacy_model)
    legacy_widths = [width for _, width, _ in legacy_model.forward_shapes[-2:]]

    set_mode("1")
    candidate_loss, candidate_cross_entropy = capture_embedding_loss(
        loss_module, candidate_model, batch, device, 0.05
    )
    candidate_loss.backward()
    candidate_grads = [parameter.grad for parameter in candidate_model.parameters()]
    candidate_model.forward_shapes.clear()
    candidate_model.prepare_calls = 0
    candidate_negative_embeddings = torch.cat(
        loss_module._negative_length_regroup_embeddings(
            candidate_model, batch, device, ["negative_1", "negative_2"]
        ),
        dim=0,
    )
    direct_prepare_calls = candidate_model.prepare_calls
    candidate_positions = total_positions(candidate_model)
    candidate_widths = [width for _, width, _ in candidate_model.forward_shapes[-2:]]

    expected = expected_embeddings(loss_module, candidate_model, batch)
    expected_native_logits, expected_native_labels = production_logits_for(
        loss_module, legacy_model, batch, use_candidate_path=False
    )
    expected_candidate_logits, expected_candidate_labels = production_logits_for(
        loss_module, candidate_model, batch, use_candidate_path=True
    )

    if not torch.allclose(legacy_loss, candidate_loss, rtol=0, atol=1e-6):
        print(f"FAIL: loss changed: {legacy_loss} -> {candidate_loss}")
        return 1
    if not torch.allclose(
        legacy_negative_embeddings,
        candidate_negative_embeddings,
        rtol=0,
        atol=1e-6,
    ):
        print("FAIL: regrouped embeddings are not restored to original slots")
        return 1
    if not torch.allclose(expected, candidate_negative_embeddings, rtol=0, atol=1e-6):
        print("FAIL: per-candidate embeddings do not match original slots")
        return 1
    if expected_native_labels.tolist() != [0, 3, 6]:
        print(f"FAIL: native labels {expected_native_labels.tolist()}")
        return 1
    if expected_candidate_labels.tolist() != [0, 3, 6]:
        print(f"FAIL: candidate labels {expected_candidate_labels.tolist()}")
        return 1
    if legacy_cross_entropy["labels"].tolist() != [0, 3, 6]:
        print(
            "FAIL: native cross-entropy labels "
            f"{legacy_cross_entropy['labels'].tolist()}"
        )
        return 1
    if candidate_cross_entropy["labels"].tolist() != [0, 3, 6]:
        print(
            "FAIL: candidate cross-entropy labels "
            f"{candidate_cross_entropy['labels'].tolist()}"
        )
        return 1
    native_logits_max_error = float(
        (legacy_cross_entropy["logits"] - expected_native_logits).abs().max()
    )
    candidate_logits_max_error = float(
        (candidate_cross_entropy["logits"] - expected_candidate_logits).abs().max()
    )
    if native_logits_max_error != 0 or candidate_logits_max_error != 0:
        print(
            "FAIL: cross-entropy logits do not match production grouping: "
            f"native={native_logits_max_error}, candidate={candidate_logits_max_error}"
        )
        return 1
    if candidate_positions != 48:
        print(f"FAIL: candidate padded positions {candidate_positions}, expected 48")
        return 1
    if candidate_widths != [12, 4]:
        print(f"FAIL: candidate widths {candidate_widths}, expected [12, 4]")
        return 1
    if legacy_positions != 69:
        print(f"FAIL: legacy padded positions {legacy_positions}, expected 69")
        return 1
    if legacy_widths != [12, 11]:
        print(f"FAIL: legacy widths {legacy_widths}, expected [12, 11]")
        return 1
    if direct_prepare_calls != 1:
        print(
            "FAIL: regrouping did not flatten negative tokenization: "
            f"direct calls {direct_prepare_calls}"
        )
        return 1

    set_mode("1")
    direct_result = loss_module._negative_length_regroup_embeddings(
        left_model, batch, device, ["negative_1", "negative_2"]
    )
    set_mode(None)
    left_legacy_loss = loss_module.embedding_loss(
        left_legacy_model, batch, device, 0.05
    )
    set_mode("1")
    if direct_result is not None:
        print("FAIL: left-padded layout was not rejected")
        return 1
    left_model.prepare_calls = 0
    left_model.forward_shapes.clear()
    left_model.forward_features.clear()
    left_loss = loss_module.embedding_loss(left_model, batch, device, 0.05)
    fallback_prepare_calls = left_model.prepare_calls
    left_negative_features = left_model.forward_features[-2:]
    if not torch.allclose(left_loss, left_legacy_loss, rtol=0, atol=1e-6):
        print(
            "FAIL: left-padding fallback changed loss: "
            f"{left_loss} -> {left_legacy_loss}"
        )
        return 1
    if [width for _, width, _ in left_model.forward_shapes[-2:]] != [12, 11]:
        print(
            "FAIL: left-padding fallback did not use native slots: "
            f"{left_model.forward_shapes[-2:]}"
        )
        return 1
    if fallback_prepare_calls != 5:
        print(
            "FAIL: left-padding fallback did not tokenize native slots: "
            f"{fallback_prepare_calls}"
        )
        return 1
    for index, key in enumerate(("negative_1", "negative_2")):
        fallback_features = left_negative_features[index]
        native_features = left_model.prepare_embedding_inputs(batch[key])
        if (
            fallback_features["attention_mask"].tolist()
            != native_features["attention_mask"].tolist()
        ):
            print(f"FAIL: left-padding fallback mask changed for {key}")
            return 1
        if valid_token_ids(fallback_features) != valid_token_ids(native_features):
            print(f"FAIL: left-padding fallback token order changed for {key}")
            return 1

    for index, (legacy_grad, candidate_grad) in enumerate(
        zip(legacy_grads, candidate_grads, strict=True)
    ):
        if not torch.allclose(legacy_grad, candidate_grad, rtol=1e-5, atol=1e-6):
            print(f"FAIL: parameter gradient {index} changed after regrouping")
            return 1

    swapped_logits, swapped_labels = production_logits_for(
        loss_module, negative_swap_model, batch, use_candidate_path=True
    )
    if negative_swap_model.forward_shapes[-2:] != [(3, 12, 30), (3, 4, 7)]:
        print(
            "FAIL: candidate-path widths are wrong: "
            f"{negative_swap_model.forward_shapes[-2:]}"
        )
        return 1
    expected_swapped_logits = expected_candidate_logits.clone()
    expected_swapped_logits[:, [1, 5]] = expected_candidate_logits[:, [5, 1]]
    if not torch.equal(swapped_logits, expected_swapped_logits):
        print("FAIL: negative-only swap did not interchange expected logits columns")
        return 1
    if not torch.equal(swapped_labels, expected_candidate_labels):
        print("FAIL: negative-only swap changed labels")
        return 1

    set_mode("1")
    for name, mask in (
        ("non-binary", torch.tensor([[1.0, 0.25, 0.0]])),
        ("all-zero", torch.tensor([[0.0, 0.0, 0.0]])),
        ("nan-inf", torch.tensor([[float("nan"), float("inf"), 0.0]])),
        ("inf-negative-inf", torch.tensor([[float("inf"), 0.0, float("-inf")]])),
    ):
        invalid_model = MaskOverrideEncoder(mask).eval()
        copy_state(legacy_model, invalid_model)
        invalid_result = loss_module._negative_length_regroup_embeddings(
            invalid_model, batch, device, ["negative_1", "negative_2"]
        )
        if invalid_result is not None:
            print(f"FAIL: {name} mask was not rejected")
            return 1
    set_mode("1")
    left_direct_result = loss_module._negative_length_regroup_embeddings(
        left_model, batch, device, ["negative_1", "negative_2"]
    )
    if left_direct_result is not None:
        print("FAIL: left-padded layout was not rejected")
        return 1

    empty_width_model = MaskOverrideEncoder(torch.empty(1, 0)).eval()
    copy_state(legacy_model, empty_width_model)
    if loss_module._negative_length_regroup_embeddings(
        empty_width_model, batch, device, ["negative_1", "negative_2"]
    ) is not None:
        print("FAIL: empty sequence width was not rejected")
        return 1

    empty_batch = {
        key: [] for key in ("anchor", "positive", "negative_1", "negative_2")
    }
    if loss_module._negative_length_regroup_embeddings(
        legacy_model, empty_batch, device, ["negative_1", "negative_2"]
    ) is not None:
        print("FAIL: empty batch was not rejected")
        return 1

    print(
        "PASS: width 72->48; actual cross-entropy logits/labels match; "
        "negative-only swap interchanges exactly two negative columns"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
