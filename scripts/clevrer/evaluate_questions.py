#!/usr/bin/env python3
"""Evaluate the In-JEPA CLEVRER question-answer reader."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
from pathlib import Path
from types import SimpleNamespace


FIXED_START_SEED = 0x13526B0
VALIDATION_QUESTION_COUNT = 76_368
QUESTION_TYPES = ("descriptive", "explanatory", "predictive", "counterfactual")


def fixed_start(dataset, video_name, scene_id, question_id):
    choices = dataset.valid_idx[video_name]
    key = f"{FIXED_START_SEED}:{dataset.split}:{video_name}:{scene_id}:{question_id}"
    index = int.from_bytes(hashlib.md5(key.encode(), usedforsecurity=False).digest()[:4], "big")
    return choices[index % len(choices)]


class FixedStartDataset:
    def __init__(self, dataset, tokenize):
        self.dataset = dataset
        self.tokenize = tokenize

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = self.tokenize(self.dataset, index)
        video_name = f"video_{item['scene_index']:05d}.mp4"
        start = fixed_start(self.dataset, video_name, item["scene_index"], item["question_id"])
        item["start_idx"] = start
        item["video_emb"] = self.dataset._get_slots(index, start)
        return item


def validation_slots(rollout_path):
    with rollout_path.open("rb") as stream:
        slots = pickle.load(stream)["val"]
    result = {}
    for name, value in slots.items():
        match = re.fullmatch(r"(?:video_)?(\d+)(?:_pixels)?\.mp4", name)
        if match is None or value.shape != (160, 7, 128):
            raise ValueError(f"Invalid validation rollout: {name}")
        video_name = f"video_{int(match[1]):05d}.mp4"
        if video_name in result:
            raise ValueError(f"Duplicate validation video: {video_name}")
        result[video_name] = value
    if set(result) != {f"video_{scene:05d}.mp4" for scene in range(10000, 15000)}:
        raise ValueError("Expected exactly the 5,000 official validation videos")
    return result


def reader_settings(vocab):
    return SimpleNamespace(
        model="CLEVRERAloe", vocab_file=str(vocab), max_question_len=20,
        transformer_dict=dict(
            input_len=207, input_dim=16, pos_enc="learnable", num_layers=12,
            num_heads=8, ffn_dim=512, norm_first=True, cls_mlp_size=128,
        ),
        vision_dict=dict(vision_dim=128), loss_dict=dict(use_mask_obj_loss=False),
    )


def score(model, loader, dataset, device):
    import torch

    expected = {}
    for question in dataset.cls_questions + dataset.mc_questions:
        key = (question["scene_index"], question["question_id"])
        choice_ids = question.get("choice_id", [])
        if key in expected or len(choice_ids) != len(set(choice_ids)):
            raise ValueError(f"Duplicate question or choice ID: {key}")
        expected[key] = (question["q_subtype"], set(choice_ids))
    if len(expected) != VALIDATION_QUESTION_COUNT:
        raise ValueError(f"Expected 76,368 validation questions, received {len(expected)}")
    seen = set()
    metrics = {"overall_accuracy": [0, 0], "descriptive_accuracy": [0, 0]}
    for name in QUESTION_TYPES[1:]:
        metrics[f"{name}_accuracy_per_question"] = [0, 0]
        metrics[f"{name}_accuracy_per_option"] = [0, 0]

    def add(metric, correct, total):
        metrics[metric][0] += correct
        metrics[metric][1] += total

    with torch.inference_mode():
        for batch in loader:
            logits = model({key: value.to(device) for key, value in batch.items()})
            classification = logits["cls_answer_logits"]
            choices = logits["mc_answer_logits"]
            cls_correct = [] if classification is None else (classification.argmax(-1).cpu() == batch["cls_label"]).tolist()
            mc_correct = None if choices is None else (choices.reshape(-1).cpu() > 0) == batch["mc_label"].bool()
            keys = list(zip(batch["scene_index"].tolist(), batch["question_id"].tolist()))
            for row, key in enumerate(keys):
                if key in seen or key not in expected:
                    raise ValueError(f"Unexpected or duplicate question: {key}")
                seen.add(key)
                question_type, expected_choices = expected[key]
                if row < len(cls_correct):
                    if question_type != 0 or expected_choices:
                        raise ValueError(f"Classification ID mismatch: {key}")
                    correct = int(cls_correct[row])
                    add("descriptive_accuracy", correct, 1)
                else:
                    group = row - len(cls_correct)
                    mask = batch["mc_flag"] == group
                    ids = batch["mc_choice_id"][mask].tolist()
                    if question_type == 0 or len(ids) != len(expected_choices) or set(ids) != expected_choices:
                        raise ValueError(f"Multiple-choice ID mismatch: {key}")
                    scores = mc_correct[mask]
                    correct = int(scores.all())
                    name = QUESTION_TYPES[question_type]
                    add(f"{name}_accuracy_per_question", correct, 1)
                    add(f"{name}_accuracy_per_option", int(scores.sum()), len(ids))
                add("overall_accuracy", correct, 1)
    if seen != expected.keys():
        raise ValueError(f"Missing {len(expected.keys() - seen)} question IDs")
    return {metric: dict(correct=correct, total=total, percent=100 * correct / total)
            for metric, (correct, total) in metrics.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("rollout", "questions-root", "vocab", "reader-checkpoint", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import torch
    from torch.utils.data import DataLoader
    from slotformer.clevrer_vqa import build_model
    from slotformer.clevrer_vqa.datasets.clevrer import (
        CLEVRERVQADataset, CLEVRERSlotsVQADataset, clevrer_collate_fn,
    )

    dataset = CLEVRERSlotsVQADataset(
        data_root=str(args.questions_root), video_slots=validation_slots(args.rollout),
        vocab_file=str(args.vocab), clevrer_transforms=None, split="val",
        max_n_objects=6, video_len=128, n_sample_frames=25,
        max_question_len=20, max_choice_len=12, shuffle_obj=False,
    )
    model = build_model(reader_settings(args.vocab))
    checkpoint = torch.load(args.reader_checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model = model.to(args.device).eval()
    loader = DataLoader(
        FixedStartDataset(dataset, CLEVRERVQADataset.__getitem__), batch_size=1024,
        shuffle=False, num_workers=4, collate_fn=clevrer_collate_fn,
        pin_memory=args.device.startswith("cuda"),
    )
    metrics = score(model, loader, dataset, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
