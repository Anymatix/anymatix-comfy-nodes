#!/usr/bin/env python3
"""
ALPHAANYTHING (QWEN): THE ALPHA DECODER IS THE PUBLISHED ONE, AND RGBA COMES OUT.

No weights are read and nothing is inferred. The alpha decoder is built for
the Qwen-Image VAE's decoder (ComfyUI's Wan 2.1 VAE: dim 96, mults 1/2/4/4,
two residual blocks per stage, three per up stage) and its size is held
against the published file: 12,253,030 fp32 parameters are 49,012,120 bytes,
and both published alpha_decoder.safetensors are 49,029,008 / 49,029,120
bytes, the difference being the safetensors header of 163 tensors.

    python3 -m pytest tests/test_alpha_anything.py -q
"""
import ast
import importlib.util
import os

import pytest

torch = pytest.importorskip("torch")

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_SPEC = importlib.util.spec_from_file_location("anymatix_alpha_anything", os.path.join(_ROOT, "anymatix_alpha_anything.py"))
aa = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(aa)

#: What `_inspect_qwen_decoder` reads off the Qwen-Image VAE decoder.
QWEN_CONV_IN = 384
QWEN_MID = [384, 384]
QWEN_UP = [[384] * 3, [384] * 3, [192] * 3, [96] * 3]
QWEN_UP_HAS_UPSAMPLE = [True, True, True, False]


def _decoder():
    return aa.BlockTriangularAlphaDecoder(
        QWEN_CONV_IN, QWEN_MID, QWEN_UP, QWEN_UP_HAS_UPSAMPLE, aa.ALPHAANYTHING_QWEN_DECODER_CONFIG
    )


def test_the_alpha_decoder_is_the_size_of_the_published_file():
    sd = _decoder().state_dict()
    params = sum(t.numel() for t in sd.values())
    assert len(sd) == 163
    assert params == 12_253_030
    header = 49_029_008 - params * 4
    assert 0 < header < 32 * 1024


class _Res(torch.nn.Module):
    def __init__(self, out_dim):
        super().__init__()
        self.out_dim = out_dim


class _Resample(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mode = "upsample2d"
        self.resample = torch.nn.Identity()


class _Attention(torch.nn.Module):
    pass


def test_inspecting_a_qwen_shaped_decoder_gives_the_qwen_channels():
    decoder = torch.nn.Module()
    decoder.conv1 = torch.nn.Conv3d(16, 384, 1)
    decoder.middle = torch.nn.Sequential(_Res(384), _Attention(), _Res(384))
    ups = []
    for i, dim in enumerate([384, 384, 192, 96]):
        ups += [_Res(dim) for _ in range(3)]
        if i != 3:
            ups.append(_Resample())
    decoder.upsamples = torch.nn.Sequential(*ups)
    assert aa._inspect_qwen_decoder(decoder) == (QWEN_CONV_IN, QWEN_MID, QWEN_UP, QWEN_UP_HAS_UPSAMPLE)


def test_the_lora_gets_its_trained_alpha_and_nothing_else_changes():
    sd = {"blocks.0.attn.to_q.lora_A.weight": torch.zeros(64, 8), "blocks.0.attn.to_q.lora_B.weight": torch.zeros(8, 64)}
    out = aa._inject_lora_alpha(sd, aa.ALPHAANYTHING_LORA_ALPHA)
    assert float(out["blocks.0.attn.to_q.alpha"]) == 128.0
    assert set(out) == set(sd) | {"blocks.0.attn.to_q.alpha"}


def test_decoded_rgb_and_score_become_an_rgba_image_and_its_mask():
    rgb = torch.full((1, 3, 4, 6), -1.0)
    rgb[:, 0] = 1.0
    score = torch.full((1, 1, 4, 6), -1.0)
    score[..., :3] = 1.0
    image, mask = aa.rgba_from_decode(rgb, score)
    assert image.shape == (1, 4, 6, 4)
    assert mask.shape == (1, 4, 6)
    assert torch.allclose(image[..., 0], torch.ones(1, 4, 6))
    assert torch.allclose(image[..., 1], torch.zeros(1, 4, 6))
    assert torch.allclose(mask[..., :3], torch.ones(1, 4, 3))
    assert torch.allclose(mask[..., 3:], torch.zeros(1, 4, 3))
    assert torch.equal(image[..., 3], mask)


def test_only_the_qwen_vae_is_accepted():
    qwen = torch.nn.Module()
    qwen.conv2 = torch.nn.Identity()
    qwen.decoder = torch.nn.Module()
    qwen.decoder.upsamples = torch.nn.Sequential()
    assert aa.is_qwen_image_vae(qwen)
    other = torch.nn.Module()
    other.decoder = torch.nn.Module()
    assert not aa.is_qwen_image_vae(other)


def test_no_flux_path_and_no_download_are_ported():
    source = open(os.path.join(_ROOT, "anymatix_alpha_anything.py"), encoding="utf-8").read()
    assert "hf_hub_download" not in source
    assert "_decode_rgba_flux2" not in source


def test_both_nodes_take_fetched_paths_and_are_registered():
    tree = ast.parse(open(os.path.join(_ROOT, "anymatix_alpha_anything.py"), encoding="utf-8").read())
    classes = {n.name: ast.unparse(n) for n in tree.body if isinstance(n, ast.ClassDef)}
    assert "'lora_name': ('STRING', {})" in classes["AnymatixAlphaAnythingLora"]
    assert "'alpha_decoder_name': ('STRING', {})" in classes["AnymatixAlphaAnythingDecode"]
    assert "RETURN_TYPES = ('IMAGE',)" in classes["AnymatixAlphaAnythingDecode"]
    init = open(os.path.join(_ROOT, "__init__.py"), encoding="utf-8").read()
    assert '"AnymatixAlphaAnythingLora": AnymatixAlphaAnythingLora' in init
    assert '"AnymatixAlphaAnythingDecode": AnymatixAlphaAnythingDecode' in init
