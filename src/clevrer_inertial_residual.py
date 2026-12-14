"""Inertial residuals, training statistics, and deterministic token selection."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch


SELECTOR_VERSION = "clevrer-ir-selector-v1"
NORMALIZATION_SCHEMA_VERSION = "clevrer-ir-normalization-v1"
HISTORY_FRAMES = 6
OLS_SOURCE_INDICES = (0, 1, 2, 3, 4)
RESIDUAL_FRAME_INDEX = 5
# Least-squares extrapolation from t={0,1,2,3,4} to t=5.
OLS_FRAME6_WEIGHTS = (-0.4, -0.1, 0.2, 0.5, 0.8)


class InertialResidualError(ValueError):
    """Raised when the frozen inertial-residual contract is violated."""


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Return a content SHA-256 without loading the whole file into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def canonical_sample_uid(
    video_key: str,
    start_frame: int,
    *,
    history_frames: int = HISTORY_FRAMES,
    pred_frames: int = 10,
    frameskip: int = 2,
) -> str:
    """Return a collision-checkable canonical identity for one predictor window."""

    payload = {
        "frameskip": int(frameskip),
        "history_frames": int(history_frames),
        "pred_frames": int(pred_frames),
        "start_frame": int(start_frame),
        "video_key": str(video_key),
    }
    return json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def sample_uid_manifest_sha256(sample_uids: Iterable[str]) -> str:
    """Hash ordered IDs; order is part of the training-data contract."""

    digest = hashlib.sha256()
    for sample_uid in sample_uids:
        digest.update(str(sample_uid).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _u64(*parts: object) -> int:
    """Stable process-independent keyed draw; never use Python's randomized hash."""

    encoded = "\x1f".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(encoded, digest_size=8).digest(), "big")


def _positive_rng_seed(*parts: object) -> int:
    """Produce a torch-compatible non-negative seed."""

    return _u64(*parts) & ((1 << 63) - 1)


def _uniform_bounded(*parts: object, bound: int) -> int:
    """Return an exactly uniform bounded integer from deterministic hash draws.

    A bare ``u64 % bound`` has a tiny modulo bias whenever ``bound`` does not
    divide ``2**64``.  Rejection sampling removes that bias while remaining a
    pure function of the declared selector key.  The retry probability for
    ``bound=5`` is 1 / 2**64 in the first draw.
    """

    if int(bound) <= 0:
        raise InertialResidualError(f"bound must be positive, got {bound}")
    space = 1 << 64
    accepted = space - (space % int(bound))
    attempt = 0
    while True:
        draw = _u64(*parts, "rejection_attempt", attempt)
        if draw < accepted:
            return draw % int(bound)
        attempt += 1


def eligible_residual_slots(num_slots: int) -> tuple[int, ...]:
    """Use each visual object slot as a candidate for a residual token."""

    if int(num_slots) <= 0:
        raise InertialResidualError(f"num_slots must be positive, got {num_slots}")
    return tuple(range(int(num_slots)))


def ols_extrapolation_weights(history_frames: int) -> tuple[float, ...]:
    """Return analytic OLS weights for predicting the final observed frame.

    For a history of length ``H``, fit a line to the observed frames at
    integer times ``0..H-2`` and extrapolate it to ``H-1``.  The coefficients
    are generated from the closed-form least-squares solution: no fitted or
    learned temporal regressor is introduced.  ``H=6`` is kept bitwise
    compatible with the closed-form H=6 coefficients after FP32 conversion.
    """

    history_frames = int(history_frames)
    if history_frames < 3:
        raise InertialResidualError("OLS residual requires at least three history frames")
    source_count = history_frames - 1
    source_times = tuple(range(source_count))
    mean_time = sum(source_times) / float(source_count)
    denominator = sum((time - mean_time) ** 2 for time in source_times)
    target_time = float(history_frames - 1)
    weights = tuple(
        1.0 / float(source_count)
        + (target_time - mean_time) * (time - mean_time) / denominator
        for time in source_times
    )
    if history_frames == HISTORY_FRAMES:
        closed_form = tuple(float(value) for value in OLS_FRAME6_WEIGHTS)
        if any(
            abs(actual - expected) > 1e-12
            for actual, expected in zip(weights, closed_form)
        ):
            raise AssertionError("analytic H=6 OLS weights drifted from the frozen contract")
        return closed_form
    return weights


def residual_from_history(history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the final-observation inertial residual for an ``H``-frame history.

    The OLS fit receives only ``history[:, :H-1]``; the final observed frame is
    used solely to form the residual.  Therefore no future target can reach
    this construction.
    """

    if history.ndim != 4 or history.shape[1] < 3:
        raise InertialResidualError(
            "history must be (B,H,S,D) with H>=3; got " f"{tuple(history.shape)}"
        )
    history_frames = int(history.shape[1])
    weights = torch.as_tensor(
        ols_extrapolation_weights(history_frames),
        device=history.device,
        dtype=history.dtype,
    ).view(1, history_frames - 1, 1, 1)
    predicted_last = (history[:, :-1] * weights).sum(dim=1)
    return history[:, -1] - predicted_last, predicted_last


@dataclass(frozen=True)
class NormalizationStats:
    """External train-split-only median/MAD sidecar.

    Tensor values stay outside the base predictor state dict.  The caller owns the file hash
    and records it in the run record and checkpoint sidecar.
    """

    median: torch.Tensor
    mad: torch.Tensor
    source_split: str
    source_slot_pkl_sha256: str
    sample_uid_sha256: str
    num_windows: int
    num_slots: int
    slot_dim: int
    history_frames: int
    frameskip: int
    eligible_slot_ids: tuple[int, ...]
    epsilon: float = 1e-6
    schema_version: str = NORMALIZATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        median = torch.as_tensor(self.median, dtype=torch.float32).detach().cpu()
        mad = torch.as_tensor(self.mad, dtype=torch.float32).detach().cpu()
        object.__setattr__(self, "median", median)
        object.__setattr__(self, "mad", mad)
        if self.schema_version != NORMALIZATION_SCHEMA_VERSION:
            raise InertialResidualError(f"unexpected stats schema {self.schema_version}")
        if self.source_split != "train":
            raise InertialResidualError(
                "normalization statistics must be fitted on source_split='train' only"
            )
        if median.ndim != 1 or mad.ndim != 1 or median.shape != mad.shape:
            raise InertialResidualError("median and MAD must be same-length 1D vectors")
        if int(median.numel()) != int(self.slot_dim):
            raise InertialResidualError(
                f"stats slot_dim={self.slot_dim} but vectors have {median.numel()} entries"
            )
        if not torch.isfinite(median).all() or not torch.isfinite(mad).all():
            raise InertialResidualError("median/MAD contain non-finite values")
        if bool((mad < 0).any()):
            raise InertialResidualError("MAD must be non-negative")
        if int(self.history_frames) < 3:
            raise InertialResidualError(
                "history_frames must be at least three, "
                f"got {self.history_frames}"
            )
        if tuple(self.eligible_slot_ids) != eligible_residual_slots(self.num_slots):
            raise InertialResidualError(
                "normalization must include all visual slots"
            )
        if not math.isfinite(float(self.epsilon)) or float(self.epsilon) <= 0:
            raise InertialResidualError("epsilon must be finite and positive")

    @classmethod
    def from_json(cls, path: str | Path) -> "NormalizationStats":
        with Path(path).open() as handle:
            payload = json.load(handle)
        return cls(
            median=torch.tensor(payload["median"], dtype=torch.float32),
            mad=torch.tensor(payload["mad"], dtype=torch.float32),
            source_split=payload["source_split"],
            source_slot_pkl_sha256=payload["source_slot_pkl_sha256"],
            sample_uid_sha256=payload["sample_uid_sha256"],
            num_windows=int(payload["num_windows"]),
            num_slots=int(payload["num_slots"]),
            slot_dim=int(payload["slot_dim"]),
            history_frames=int(payload["history_frames"]),
            frameskip=int(payload["frameskip"]),
            eligible_slot_ids=tuple(int(value) for value in payload["eligible_slot_ids"]),
            epsilon=float(payload.get("epsilon", 1e-6)),
            schema_version=payload.get("schema_version", NORMALIZATION_SCHEMA_VERSION),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "eligible_slot_ids": list(self.eligible_slot_ids),
            "epsilon": float(self.epsilon),
            "frameskip": int(self.frameskip),
            "history_frames": int(self.history_frames),
            "mad": [float(value) for value in self.mad.tolist()],
            "median": [float(value) for value in self.median.tolist()],
            "num_slots": int(self.num_slots),
            "num_windows": int(self.num_windows),
            "sample_uid_sha256": self.sample_uid_sha256,
            "schema_version": self.schema_version,
            "slot_dim": int(self.slot_dim),
            "source_slot_pkl_sha256": self.source_slot_pkl_sha256,
            "source_split": self.source_split,
        }


@dataclass(frozen=True)
class SelectionResult:
    """Per-sample deterministic count and selected-slot mask."""

    counts: torch.Tensor
    selected_mask: torch.Tensor
    eligible_slot_ids: tuple[int, ...]
    selector_version: str = SELECTOR_VERSION

    def selected_indices(self, batch_index: int) -> tuple[int, ...]:
        return tuple(torch.nonzero(self.selected_mask[batch_index], as_tuple=False).flatten().tolist())


class ResidualTokenSelector:
    """Pure deterministic K/slot selection keyed by ``(seed, epoch, sample_uid)``."""

    def __init__(
        self,
        *,
        seed: int,
        eligible_slot_ids: Sequence[int],
        max_k: int = 4,
    ) -> None:
        self.seed = int(seed)
        self.eligible_slot_ids = tuple(int(slot_id) for slot_id in eligible_slot_ids)
        self.max_k = int(max_k)
        if not self.eligible_slot_ids:
            raise InertialResidualError("at least one eligible slot is required")
        if len(set(self.eligible_slot_ids)) != len(self.eligible_slot_ids):
            raise InertialResidualError("eligible slot IDs must be unique")
        if self.max_k < 0 or self.max_k > len(self.eligible_slot_ids):
            raise InertialResidualError(
                f"max_k={self.max_k} invalid for {len(self.eligible_slot_ids)} eligible slots"
            )

    def _count(self, sample_uid: str, epoch: int) -> int:
        return _uniform_bounded(
            SELECTOR_VERSION,
            self.seed,
            int(epoch),
            sample_uid,
            "count",
            bound=self.max_k + 1,
        )

    def _ranked_slots(self, sample_uid: str, epoch: int) -> tuple[int, ...]:
        ranked = [
            (
                _u64(
                    SELECTOR_VERSION,
                    self.seed,
                    int(epoch),
                    sample_uid,
                    "slot_rank",
                    slot_id,
                ),
                slot_id,
            )
            for slot_id in self.eligible_slot_ids
        ]
        return tuple(slot_id for _, slot_id in sorted(ranked))

    def select(
        self,
        sample_uids: Sequence[str],
        *,
        epoch: int,
        num_slots: int,
        device: torch.device | str | None = None,
    ) -> SelectionResult:
        if len(set(sample_uids)) != len(sample_uids):
            raise InertialResidualError("sample_uids must be unique within each batch")
        if tuple(self.eligible_slot_ids) != eligible_residual_slots(num_slots):
            raise InertialResidualError(
                "selector eligibility does not match the clean predictor model tensor semantics"
            )
        selected_mask = torch.zeros(
            len(sample_uids), int(num_slots), dtype=torch.bool, device=device
        )
        counts = torch.empty(len(sample_uids), dtype=torch.long, device=device)
        for batch_index, sample_uid in enumerate(sample_uids):
            k = self._count(str(sample_uid), int(epoch))
            slots = self._ranked_slots(str(sample_uid), int(epoch))[:k]
            counts[batch_index] = k
            if slots:
                selected_mask[batch_index, torch.tensor(slots, device=selected_mask.device)] = True
        return SelectionResult(
            counts=counts,
            selected_mask=selected_mask,
            eligible_slot_ids=self.eligible_slot_ids,
        )

    def count_distribution(self, sample_uids: Sequence[str], *, epoch: int) -> dict[int, int]:
        distribution = {count: 0 for count in range(self.max_k + 1)}
        for sample_uid in sample_uids:
            distribution[self._count(str(sample_uid), int(epoch))] += 1
        return distribution


def deterministic_epoch_seed(seed: int, epoch: int, namespace: str) -> int:
    """Stable seed for sampler and worker namespaces; independent of process history."""

    return _positive_rng_seed(SELECTOR_VERSION, int(seed), int(epoch), str(namespace))
