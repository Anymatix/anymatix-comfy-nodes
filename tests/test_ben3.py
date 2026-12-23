#!/usr/bin/env python3
"""
BEN3 LOADS AS A BACKGROUND_REMOVAL MODEL, AND PICKS ITS BEST MASK.

No weights are read and nothing is inferred: the network is built on the
`meta` device, which allocates nothing, so what is checked is that its names
are the names the published file carries (371 of them, as the model card
says) and that the small functions around it do what the reference inference
does.

    python3 -m pytest tests/test_ben3.py -q
"""
import ast
import importlib.util
import os
import sys
import types
from unittest import mock

import pytest

torch = pytest.importorskip("torch")

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ben3 = _load("anymatix_ben3")


def _meta_model():
    pytest.importorskip("transformers")
    model_module = _load("anymatix_ben3_model")
    with torch.device("meta"):
        return model_module.DPTSegmentation()


def test_the_network_has_the_published_files_371_tensors():
    keys = list(_meta_model().state_dict().keys())
    assert len(keys) == 371
    assert ben3.BEN3_SIGNATURE in keys


def test_old_encoder_names_move_to_where_this_transformers_keeps_them():
    expected = set(_meta_model().state_dict().keys())
    # The published file's names, as transformers 4.56 built them.
    published = {}
    for key in expected:
        if key.startswith("encoder.model."):
            published["encoder." + key[len("encoder.model."):]] = None
        else:
            published[key] = None
    assert set(ben3.remap_encoder_keys(published, expected)) == expected


def test_names_already_right_are_left_alone():
    expected = {"encoder.model.layer.0.w", "seg_head.x"}
    sd = {"encoder.model.layer.0.w": 1, "seg_head.x": 2}
    assert ben3.remap_encoder_keys(sd, expected) == sd


def test_ben3_weights_are_told_from_birefnet_by_their_mask_head():
    assert ben3.is_ben3_state_dict({ben3.BEN3_SIGNATURE: 0})
    assert not ben3.is_ben3_state_dict({"bb.layers.1.blocks.0.attn.relative_position_index": 0})


def test_the_best_scored_candidate_is_the_mask():
    logits = torch.zeros(2, 3, 4, 4)
    logits[0, 1] = 10.0   # image 0: candidate 1 is all foreground
    logits[1, 2] = -10.0  # image 1: candidate 2 is all background
    scores = torch.tensor([[0.0, 5.0, 1.0], [0.0, 1.0, 9.0]])
    mask = ben3.best_mask(logits, scores)
    assert mask.shape == (2, 4, 4)
    assert torch.all(mask[0] > 0.99)
    assert torch.all(mask[1] < 0.01)


def test_input_is_1024_square_and_imagenet_normalised():
    image = torch.full((1, 300, 200, 3), 0.485)
    pixels = ben3.preprocess(image)
    assert pixels.shape == (1, 3, 1024, 1024)
    assert torch.allclose(pixels[0, 0], torch.zeros(1024, 1024), atol=1e-5)


def test_the_mask_comes_back_at_the_pictures_size_and_in_range():
    mask = ben3.mask_to_size(torch.rand(1, 1024, 1024) * 1.5, 300, 200)
    assert mask.shape == (1, 300, 200)
    assert float(mask.max()) <= 1.0 and float(mask.min()) >= 0.0


def test_the_loader_sends_ben3_weights_to_ben3():
    tree = ast.parse(open(os.path.join(_ROOT, "anymatix_checkpoint_fetcher.py"), encoding="utf-8").read())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AnymatixLoadBackgroundRemovalModel")
    source = ast.unparse(cls)
    assert "is_ben3_state_dict(sd)" in source
    assert "Ben3BackgroundRemoval(sd)" in source
    assert "load_background_removal_model(sd)" in source


def test_core_remove_background_may_ask_for_a_size():
    """ComfyUI 0.49's RemoveBackground calls encode_image(image, image_size=resolution)."""
    asked = []

    class Patched(ben3.Ben3BackgroundRemoval):
        def __init__(self):
            self.load_device = torch.device("cpu")
            self.patcher = None
            self.model = lambda pixels: (
                asked.append(tuple(pixels.shape)) or torch.zeros(1, 3, *pixels.shape[-2:]),
                torch.zeros(1, 3),
            )

    management = types.ModuleType("comfy.model_management")
    management.load_model_gpu = lambda patcher: None
    management.intermediate_device = lambda: torch.device("cpu")
    management.intermediate_dtype = lambda: torch.float32
    comfy = types.ModuleType("comfy")
    comfy.model_management = management
    with mock.patch.dict(sys.modules, {"comfy": comfy, "comfy.model_management": management}):
        image = torch.rand(1, 20, 30, 3)
        for size, expected in ((None, 1024), (512, 512)):
            assert Patched().encode_image(image, image_size=size).shape == (1, 20, 30)
            assert asked[-1] == (1, 3, expected, expected)
        assert Patched().encode_image(image).shape == (1, 20, 30)
