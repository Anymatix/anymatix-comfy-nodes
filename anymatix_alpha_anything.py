"""
ALPHAANYTHING: AN RGBA IMAGE FROM QWEN-IMAGE AND QWEN-IMAGE-EDIT.

AlphaAnything (WLuLi, https://github.com/WLuLi/AlphaAnything, Apache-2.0)
extends a pretrained RGB generator to RGBA with two adapters: a LoRA on the
diffusion transformer, and an "alpha decoder" that runs beside the VAE
decoder, reads its features stage by stage and predicts the alpha channel.
The weights are https://huggingface.co/WLuLi/AlphaAnything; only the two
Qwen adapters are used here, which are Apache-2.0. The FLUX.2 Klein adapters
are FLUX Non-Commercial and are deliberately not supported.

THE NETWORK AND THE DECODE are ported from ComfyUI-RMBG's
py/AILab_AlphaAnything.py (https://github.com/1038lab/ComfyUI-RMBG, commit
10a7df7d1fa3a731577ae8a59d20321ad7c37198, GPL-3.0, by 1038lab), unchanged
except that the FLUX.2 path and its auto-download are left out. Sampling is
NOT done here: the card does it with core nodes (text encode, KSampler), so
this module has two nodes and only the two steps core cannot do:

  AnymatixAlphaAnythingLora    the transformer LoRA. The file has no alpha
                               tensors; the adapters were trained with
                               alpha 128 at rank 64, which is written in
                               before loading, so strength 1 is the
                               calibrated one (as the reference inference).
  AnymatixAlphaAnythingDecode  the sampled latent through the Qwen VAE
                               decoder and the alpha decoder together:
                               an RGBA IMAGE.
"""

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

#: Both Qwen adapters' adapter_config.json, "lora": rank 64, alpha 128.
ALPHAANYTHING_LORA_ALPHA = 128.0

#: Both Qwen adapters' adapter_config.json, "vae_alpha_adapter".
ALPHAANYTHING_QWEN_DECODER_CONFIG = {
    "stage_channels": [256, 256, 192, 128, 96],
    "injection_rank": 64,
    "injection_alpha": 64,
    "injection_stage_gates": [1.0, 0.75, 0.5, 0.25, 0.25],
    "res_blocks_per_stage": 2,
    "attention_heads": 8,
    "head_channels": 128,
}


def _group_count(channels: int, maximum: int = 32) -> int:
    for groups in range(min(int(channels), int(maximum)), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def _spatial_resize_nearest_5d(value: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    batch, channels, frames, height, width = value.shape
    if (height, width) == tuple(size):
        return value
    flat = value.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
    flat = F.interpolate(flat, size=size, mode="nearest-exact")
    return flat.reshape(batch, frames, channels, *size).permute(0, 2, 1, 3, 4)


def ea_score_to_alpha(score: torch.Tensor) -> torch.Tensor:
    coordinate = ((score.float() + 1.0) * 0.5).clamp(0.0, 1.0)
    return torch.sin(coordinate * (math.pi / 2.0)).square()


class RGBToAlphaLoCon(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, rank: int, alpha: float, dropout: float = 0.0) -> None:
        super().__init__()
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Conv3d(in_channels, rank, kernel_size=1, bias=False)
        self.lora_B = nn.Conv3d(rank, out_channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False)

    def forward(self, rgb_feature: torch.Tensor) -> torch.Tensor:
        return self.lora_B(self.lora_A(self.dropout(rgb_feature))) * self.scaling


class AlphaResBlock(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        groups = _group_count(channels)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.norm2 = nn.GroupNorm(groups, channels)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        residual = self.conv1(F.silu(self.norm1(value)))
        residual = self.conv2(self.dropout(F.silu(self.norm2(residual))))
        return value + residual


class AlphaInit(nn.Module):
    def __init__(self, rgb_channels: int, alpha_channels: int) -> None:
        super().__init__()
        self.proj = nn.Conv3d(rgb_channels, alpha_channels, kernel_size=1)
        self.norm = nn.GroupNorm(_group_count(alpha_channels), alpha_channels)
        self.spatial = nn.Conv3d(alpha_channels, alpha_channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))

    def forward(self, rgb_feature: torch.Tensor) -> torch.Tensor:
        return self.spatial(F.silu(self.norm(self.proj(rgb_feature))))


class RGBToAlphaCrossAttention(nn.Module):
    def __init__(self, alpha_channels: int, rgb_channels: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = alpha_channels // heads
        self.alpha_norm = nn.GroupNorm(_group_count(alpha_channels), alpha_channels)
        self.rgb_norm = nn.GroupNorm(_group_count(rgb_channels), rgb_channels)
        self.to_q = nn.Conv2d(alpha_channels, alpha_channels, kernel_size=1)
        self.to_k = nn.Conv2d(rgb_channels, alpha_channels, kernel_size=1)
        self.to_v = nn.Conv2d(rgb_channels, alpha_channels, kernel_size=1)
        self.to_out = nn.Conv2d(alpha_channels, alpha_channels, kernel_size=1)

    def _tokens(self, value: torch.Tensor) -> torch.Tensor:
        batch_frames, _, height, width = value.shape
        value = value.flatten(2).transpose(1, 2).contiguous()
        return value.reshape(batch_frames, height * width, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, alpha: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
        batch, alpha_channels, frames, height, width = alpha.shape
        rgb_channels = rgb.shape[1]
        alpha_2d = alpha.permute(0, 2, 1, 3, 4).reshape(batch * frames, alpha_channels, height, width)
        rgb_2d = rgb.permute(0, 2, 1, 3, 4).reshape(batch * frames, rgb_channels, height, width)
        query = self._tokens(self.to_q(self.alpha_norm(alpha_2d)))
        norm_rgb = self.rgb_norm(rgb_2d)
        key = self._tokens(self.to_k(norm_rgb))
        value = self._tokens(self.to_v(norm_rgb))
        attended = F.scaled_dot_product_attention(query, key, value)
        attended = self.to_out(attended.permute(0, 1, 3, 2).reshape(batch * frames, alpha_channels, height, width))
        return alpha + attended.reshape(batch, frames, alpha_channels, height, width).permute(0, 2, 1, 3, 4)


class LearnedAlphaUpsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))

    def forward(self, value: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        return self.conv(_spatial_resize_nearest_5d(value, size))


class _AlphaInjectionStage(nn.Module):
    def __init__(
        self,
        out_channels: int,
        rgb_feature_channels: list[int],
        injection_rank: int,
        injection_alpha: float,
        dropout: float,
        res_blocks: int,
        injection_gate_init: float,
    ) -> None:
        super().__init__()
        self.injections = nn.ModuleList([
            RGBToAlphaLoCon(rgb_c, out_channels, injection_rank, alpha=injection_alpha, dropout=dropout)
            for rgb_c in rgb_feature_channels
        ])
        self.injection_normalization = 1.0 / math.sqrt(len(self.injections))
        self.injection_gate = nn.Parameter(torch.tensor(injection_gate_init, dtype=torch.float32))
        self.blocks = nn.ModuleList([AlphaResBlock(out_channels, dropout=dropout) for _ in range(res_blocks)])

    def inject(self, alpha: torch.Tensor, rgb_feature: torch.Tensor, index: int) -> torch.Tensor:
        contrib = self.injections[index](rgb_feature)
        scale = self.injection_gate.to(device=contrib.device, dtype=contrib.dtype) * self.injection_normalization
        return alpha + contrib * scale


class AlphaDecoderStage(_AlphaInjectionStage):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        rgb_feature_channels: list[int],
        injection_rank: int,
        injection_alpha: float,
        dropout: float,
        res_blocks: int,
        learned_upsample: bool,
        injection_gate_init: float,
    ) -> None:
        super().__init__(
            out_channels,
            rgb_feature_channels,
            injection_rank,
            injection_alpha,
            dropout,
            res_blocks,
            injection_gate_init,
        )
        if in_channels == out_channels:
            self.transition: nn.Module = nn.Identity()
        else:
            self.transition = nn.Conv3d(in_channels, out_channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.upsample = LearnedAlphaUpsample(out_channels) if learned_upsample else None

    def begin(self, alpha: torch.Tensor) -> torch.Tensor:
        return self.transition(alpha)

    def finish(self, alpha: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            alpha = block(alpha)
        return alpha

    def forward_upsample(self, alpha: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        if self.upsample is None:
            return alpha
        return self.upsample(alpha, size)


class AlphaMidStage(_AlphaInjectionStage):
    def __init__(
        self,
        channels: int,
        rgb_feature_channels: list[int],
        injection_rank: int,
        injection_alpha: float,
        dropout: float,
        res_blocks: int,
        attention_heads: int,
        injection_gate_init: float,
    ) -> None:
        super().__init__(
            channels,
            rgb_feature_channels,
            injection_rank,
            injection_alpha,
            dropout,
            res_blocks,
            injection_gate_init,
        )
        self.cross_attention = RGBToAlphaCrossAttention(channels, rgb_feature_channels[-1], heads=attention_heads)

    def finish(self, alpha: torch.Tensor, final_rgb_feature: torch.Tensor) -> torch.Tensor:
        alpha = self.blocks[0](alpha)
        alpha = self.cross_attention(alpha, final_rgb_feature)
        for block in self.blocks[1:]:
            alpha = block(alpha)
        return alpha


class EAScoreHead(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.input = nn.Conv3d(in_channels, hidden_channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.blocks = nn.ModuleList([AlphaResBlock(hidden_channels, dropout=dropout) for _ in range(2)])
        self.output = nn.Conv3d(hidden_channels, 1, kernel_size=(1, 3, 3), padding=(0, 1, 1))

    def forward(self, alpha: torch.Tensor) -> torch.Tensor:
        alpha = self.input(alpha)
        for block in self.blocks:
            alpha = block(alpha)
        return self.output(alpha)


class BlockTriangularAlphaDecoder(nn.Module):
    def __init__(
        self,
        conv_in_channels: int,
        mid_rgb_channels: list[int],
        up_rgb_channels: list[list[int]],
        up_has_upsample: list[bool],
        config: dict,
    ) -> None:
        super().__init__()
        stage_channels = [int(v) for v in config.get("stage_channels", [256, 256, 192, 128, 96])]
        stage_gates = [float(v) for v in config.get("injection_stage_gates", [1.0, 0.75, 0.5, 0.25, 0.25])]
        injection_rank = int(config.get("injection_rank", 64))
        injection_alpha = float(config.get("injection_alpha", injection_rank))
        dropout = float(config.get("dropout", 0.0))
        res_blocks = int(config.get("res_blocks_per_stage", 2))
        attention_heads = int(config.get("attention_heads", 8))
        head_channels = int(config.get("head_channels", 128))

        self.alpha_init = AlphaInit(int(conv_in_channels), stage_channels[0])
        self.mid_stage = AlphaMidStage(
            stage_channels[0],
            mid_rgb_channels,
            injection_rank=injection_rank,
            injection_alpha=injection_alpha,
            dropout=dropout,
            res_blocks=res_blocks,
            attention_heads=attention_heads,
            injection_gate_init=stage_gates[0],
        )
        self.up_stages = nn.ModuleList()
        prev_channels = stage_channels[0]
        for out_channels, rgb_channels, has_upsample, gate_init in zip(
            stage_channels[1:], up_rgb_channels, up_has_upsample, stage_gates[1:], strict=True
        ):
            self.up_stages.append(
                AlphaDecoderStage(
                    prev_channels,
                    out_channels,
                    rgb_channels,
                    injection_rank=injection_rank,
                    injection_alpha=injection_alpha,
                    dropout=dropout,
                    res_blocks=res_blocks,
                    learned_upsample=has_upsample,
                    injection_gate_init=gate_init,
                )
            )
            prev_channels = out_channels
        self.ea_score_head = EAScoreHead(stage_channels[-1], head_channels, dropout=dropout)


def _inspect_qwen_decoder(decoder: nn.Module) -> tuple[int, list[int], list[list[int]], list[bool]]:
    conv_in_ch = int(decoder.conv1.out_channels)
    mid_ch = [int(layer.out_dim) for layer in decoder.middle if hasattr(layer, "out_dim")]
    up_ch: list[list[int]] = []
    up_has_upsample: list[bool] = []
    stage_channels: list[int] = []
    for layer in decoder.upsamples:
        if hasattr(layer, "mode") and hasattr(layer, "resample"):
            up_ch.append(stage_channels)
            up_has_upsample.append(True)
            stage_channels = []
        elif hasattr(layer, "out_dim"):
            stage_channels.append(int(layer.out_dim))
    if stage_channels:
        up_ch.append(stage_channels)
        up_has_upsample.append(False)
    return conv_in_ch, mid_ch, up_ch, up_has_upsample


def _decode_rgba_qwen(first_stage: nn.Module, alpha_decoder: BlockTriangularAlphaDecoder, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if z.ndim == 4:
        z = z.unsqueeze(2)
    value = first_stage.conv2(z)
    decoder = first_stage.decoder
    rgb = decoder.conv1(value)
    alpha = alpha_decoder.alpha_init(rgb)

    mid_idx = 0
    for layer in decoder.middle:
        rgb = layer(rgb)
        if hasattr(layer, "out_dim"):
            alpha = alpha_decoder.mid_stage.inject(alpha, rgb, mid_idx)
            mid_idx += 1
    alpha = alpha_decoder.mid_stage.finish(alpha, rgb)

    stage_idx = 0
    res_idx = 0
    alpha_stage = alpha_decoder.up_stages[stage_idx]
    alpha = alpha_stage.begin(alpha)
    for layer in decoder.upsamples:
        if hasattr(layer, "mode") and hasattr(layer, "resample"):
            alpha = alpha_stage.finish(alpha)
            rgb = layer(rgb)
            alpha = alpha_stage.forward_upsample(alpha, (int(rgb.shape[-2]), int(rgb.shape[-1])))
            stage_idx += 1
            res_idx = 0
            alpha_stage = alpha_decoder.up_stages[stage_idx]
            alpha = alpha_stage.begin(alpha)
        else:
            rgb = layer(rgb)
            if hasattr(layer, "out_dim"):
                alpha = alpha_stage.inject(alpha, rgb, res_idx)
                res_idx += 1
    alpha = alpha_stage.finish(alpha)

    rgb = decoder.head(rgb)[:, :, 0]
    score = alpha_decoder.ea_score_head(alpha)[:, :, 0]
    return rgb.clamp(-1.0, 1.0), score


def _inject_lora_alpha(lora_sd: dict[str, torch.Tensor], lora_alpha: float) -> dict[str, torch.Tensor]:
    alpha_tensor = torch.tensor(float(lora_alpha), dtype=torch.float32)
    out = dict(lora_sd)
    for key in lora_sd:
        if key.endswith(".lora_A.weight"):
            alpha_key = f"{key.removesuffix('.lora_A.weight')}.alpha"
            if alpha_key not in out:
                out[alpha_key] = alpha_tensor
    return out


def is_qwen_image_vae(first_stage):
    """The Qwen-Image VAE (ComfyUI's Wan 2.1 VAE): what the Qwen adapters were trained on."""
    return hasattr(first_stage, "conv2") and hasattr(first_stage, "decoder") and hasattr(first_stage.decoder, "upsamples")


def rgba_from_decode(rgb, score):
    """
    rgb (B, 3, H, W) in -1..1 and score (B, 1, H, W) -> IMAGE (B, H, W, 4) and
    MASK (B, H, W), both in 0..1. The alpha is the foreground's: 1 is opaque.
    """
    rgb_01 = ((rgb.float() + 1.0) * 0.5).clamp(0.0, 1.0)
    alpha = ea_score_to_alpha(score).clamp(0.0, 1.0)
    image = torch.cat([rgb_01, alpha], dim=1).movedim(1, -1)
    return image, alpha.squeeze(1)


class AnymatixAlphaAnythingLora:
    """The AlphaAnything transformer LoRA, from a fetched path, at its calibrated scale."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "lora_name": ("STRING", {}),
                "strength_model": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 2.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "Anymatix"
    DESCRIPTION = "Applies an AlphaAnything (Qwen) RGBA LoRA at its trained alpha"

    def load(self, model, lora_name, strength_model):
        import comfy.lora
        import comfy.lora_convert
        import comfy.utils

        if strength_model == 0.0:
            return (model,)
        if not os.path.isfile(lora_name):
            raise FileNotFoundError(f"AlphaAnything LoRA not found: {lora_name}")
        lora_sd = _inject_lora_alpha(comfy.utils.load_torch_file(lora_name, safe_load=True), ALPHAANYTHING_LORA_ALPHA)
        lora_sd = comfy.lora_convert.convert_lora(lora_sd)
        key_map = comfy.lora.model_lora_keys_unet(model.model, {})
        loaded = comfy.lora.load_lora(lora_sd, key_map, log_missing=False)
        if not loaded:
            raise RuntimeError(
                "This AlphaAnything LoRA does not match the connected model: "
                "the Qwen adapters fit Qwen-Image 2512 and Qwen-Image-Edit 2511 only."
            )
        patched = model.clone()
        if not patched.add_patches(loaded, strength_model):
            raise RuntimeError("The AlphaAnything LoRA patched nothing in the connected model.")
        return (patched,)


class AnymatixAlphaAnythingDecode:
    """The latent through the Qwen VAE decoder and the alpha decoder: RGBA."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "vae": ("VAE",),
                "alpha_decoder_name": ("STRING", {}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "decode"
    CATEGORY = "Anymatix"
    DESCRIPTION = "Decodes an AlphaAnything (Qwen) latent to an RGBA image"

    def decode(self, samples, vae, alpha_decoder_name):
        import comfy.model_management
        from safetensors.torch import load_file

        vae.throw_exception_if_invalid()
        first_stage = vae.first_stage_model
        if not is_qwen_image_vae(first_stage):
            raise RuntimeError("AlphaAnything (Qwen) needs the Qwen-Image VAE (qwen_image_vae.safetensors).")
        if not os.path.isfile(alpha_decoder_name):
            raise FileNotFoundError(f"AlphaAnything alpha decoder not found: {alpha_decoder_name}")

        latent = samples["samples"]
        if latent.ndim == 4:
            latent = latent.unsqueeze(2)

        memory_required = vae.memory_used_decode(latent[:1].shape, vae.vae_dtype) * 2.5 + 2 * 1024 * 1024 * 1024
        comfy.model_management.load_models_gpu(
            [vae.patcher], memory_required=memory_required, force_full_load=vae.disable_offload
        )
        conv_in_ch, mid_ch, up_ch, up_has_upsample = _inspect_qwen_decoder(first_stage.decoder)
        alpha_decoder = BlockTriangularAlphaDecoder(
            conv_in_ch, mid_ch, up_ch, up_has_upsample, ALPHAANYTHING_QWEN_DECODER_CONFIG
        )
        alpha_decoder.load_state_dict(load_file(alpha_decoder_name, device="cpu"), strict=True)
        alpha_decoder.requires_grad_(False).eval()
        alpha_decoder = alpha_decoder.to(device=vae.device, dtype=vae.vae_dtype)

        images = []
        try:
            for index in range(latent.shape[0]):
                with torch.inference_mode():
                    sample = latent[index:index + 1].to(device=vae.device, dtype=vae.vae_dtype)
                    rgb, score = _decode_rgba_qwen(first_stage, alpha_decoder, sample)
                image, _ = rgba_from_decode(rgb.cpu(), score.cpu())
                images.append(image)
        finally:
            del alpha_decoder
            comfy.model_management.soft_empty_cache()

        device = comfy.model_management.intermediate_device()
        dtype = comfy.model_management.intermediate_dtype()
        return (torch.cat(images, dim=0).to(device=device, dtype=dtype),)
