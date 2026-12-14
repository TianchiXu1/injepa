"""Runtime adapter letting unmodified VideoSAUR consume cached DINOv2 fields."""

from __future__ import annotations

import functools
from functools import partial
from importlib.machinery import ModuleSpec
import sys
import types
from typing import Any

import numpy as np
import torch
from torch import nn


def install_import_compat() -> None:
    """Provide only the unused torchcodec byte-decoder surface when absent."""
    try:
        import torchcodec  # noqa: F401
        return
    except Exception:
        # Some shared environments contain a torchcodec package whose
        # optional FFmpeg/CUDA extension cannot load. Cached arrays never use it.
        for name in list(sys.modules):
            if name == "torchcodec" or name.startswith("torchcodec."):
                sys.modules.pop(name, None)
        pass
    torchcodec = types.ModuleType("torchcodec")
    decoders = types.ModuleType("torchcodec.decoders")
    torchcodec.__spec__ = ModuleSpec("torchcodec", loader=None)
    decoders.__spec__ = ModuleSpec("torchcodec.decoders", loader=None)

    class VideoDecoder:
        def __init__(self, *_args, **_kwargs):
            raise RuntimeError("torchcodec fallback cannot decode video bytes")

    decoders.VideoDecoder = VideoDecoder
    torchcodec.decoders = decoders
    sys.modules["torchcodec"] = torchcodec
    sys.modules["torchcodec.decoders"] = decoders


class PrecomputedFeatureEncoder(nn.Module):
    def __init__(self, output_transform: nn.Module | None = None):
        super().__init__()
        self.output_transform = output_transform

    def forward(self, cached: torch.Tensor) -> dict[str, torch.Tensor]:
        if cached.ndim != 3 or cached.shape[-2:] != (256, 768):
            raise ValueError(f"Expected [B,256,768] cached features, got {tuple(cached.shape)}")
        cached = cached.float()
        block, keys = cached.split(384, dim=-1)
        features = self.output_transform(block) if self.output_transform else block
        return {
            "features": features,
            "backbone_features": block,
            "vit_block12": block,
            "vit_block_keys12": keys,
        }


def combine_cached_fields(sample: dict[str, Any]) -> dict[str, Any]:
    block_key = "vit_block12" if "vit_block12" in sample else "vit_block12.npy"
    keys_key = (
        "vit_block_keys12"
        if "vit_block_keys12" in sample
        else "vit_block_keys12.npy"
    )
    block = np.asarray(sample.pop(block_key), dtype=np.float32)
    keys = np.asarray(sample.pop(keys_key), dtype=np.float32)
    if block.shape != keys.shape or block.shape[-2:] != (256, 384):
        raise ValueError(f"Malformed cached fields: {block.shape}, {keys.shape}")
    sample["features"] = np.concatenate((block, keys), axis=-1)
    return sample


def select_mask_resize_reference(inputs: dict[str, Any], input_key: str) -> Any:
    """Use validation spatial tensors instead of patch-feature dimensions."""
    if "segmentations" in inputs:
        return inputs["segmentations"]
    if "video" in inputs:
        return inputs["video"]
    return inputs[input_key]


def install_videosaur_patch() -> None:
    """Install a narrow in-process patch before invoking VideoSAUR train/eval."""
    install_import_compat()
    from src.third_party.videosaur.videosaur import models
    from src.third_party.videosaur.videosaur import modules
    from src.third_party.videosaur.videosaur.data import pipelines

    if getattr(models, "_movic_precomputed_installed", False):
        return

    original_build_encoder = modules.build_encoder

    def build_encoder(config, name="FrameEncoder"):
        if config.get("name") == "PrecomputedFeatureEncoder":
            output_transform = None
            if config.get("output_transform"):
                output_transform = modules.build_module(config.output_transform)
            return PrecomputedFeatureEncoder(output_transform)
        return original_build_encoder(config, name)

    modules.build_encoder = build_encoder

    original_pipeline_build = pipelines.build

    def pipeline_build(config, name="VideoPipeline", **kwargs):
        if config.get("name") == "CachedFeatureVideoPipeline":
            transforms = (
                pipelines.transforms.build(config.transforms)
                if config.get("transforms")
                else None
            )
            pipeline = pipelines.VideoPipeline(
                transforms=transforms,
                keys=tuple(config.get("keys")),
                video_size=config.get("video_size"),
                chunk_size=config.get("chunk_size", 4),
                use_chunks=config.get("use_chunks", True),
                sample_one_chunk_per_video=config.get("sample_one_chunk_per_video", False),
                shuffle=kwargs.get("shuffle", False),
                shuffle_size=config.get("shuffle_size", 100),
            )
            def apply(dataset):
                dataset = dataset.map(combine_cached_fields)
                keys_after_combine = tuple(
                    "features" if key == "vit_block12" else key
                    for key in pipeline.keys
                    if key != "vit_block_keys12"
                )
                if pipeline.use_chunks:
                    split_fn = partial(
                        pipelines.split_to_chunks,
                        keys_to_split=keys_after_combine,
                        shuffle=pipeline.shuffle or pipeline.sample_one_chunk_per_video,
                        one_chunk_per_video=pipeline.sample_one_chunk_per_video,
                        chunk_size=pipeline.chunk_size,
                    )
                    dataset = dataset.compose(split_fn)
                if pipeline.shuffle:
                    dataset = dataset.shuffle(pipeline.shuffle_size)
                if pipeline.transforms is not None:
                    dataset = dataset.map_dict(**pipeline.transforms)
                return dataset

            pipeline.apply = apply
            return pipeline
        return original_pipeline_build(config, name, **kwargs)

    pipelines.build = pipeline_build

    original_models_build = models.build

    @functools.wraps(original_models_build)
    def models_build(model_config, *args, **kwargs):
        model = original_models_build(model_config, *args, **kwargs)
        if model_config.encoder.get("name") == "PrecomputedFeatureEncoder":
            model.input_key = "features"
            model.expected_input_dims = 4
            original_process_masks = model.process_masks

            def process_masks_precomputed(self, masks, inputs, resizer):
                if resizer is None or masks is None:
                    return original_process_masks(masks, inputs, resizer)
                spatial_inputs = dict(inputs)
                spatial_inputs[self.input_key] = select_mask_resize_reference(
                    inputs, self.input_key
                )
                return original_process_masks(masks, spatial_inputs, resizer)

            model.process_masks = types.MethodType(process_masks_precomputed, model)
        return model

    models.build = models_build
    models._movic_precomputed_installed = True
