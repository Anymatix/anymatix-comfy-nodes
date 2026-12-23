"""
BEN3 AS A ComfyUI BACKGROUND_REMOVAL MODEL.

ComfyUI's `RemoveBackground` node asks its model for one thing,
`encode_image(image, image_size) -> mask` (B, H, W in 0..1), and core ComfyUI knows only
BiRefNet (`comfy/bg_removal_model.py`). This module gives BEN3 the same
shape, so a card swaps the weights and keeps the core node that applies them.

What BEN3 does differently, and why it is here and not in core: it predicts
THREE candidate masks and a score for each, and the mask to use is the
best-scored one (the multi-hypothesis head of PramaLLC's model). The input is
1024 x 1024, ImageNet-normalised, as in the reference inference of
ComfyUI-RMBG (GPL-3.0, read, not copied).

The weights were converted from a transformers version whose DINOv3 encoder
kept its blocks at `encoder.layer.*`; transformers 5 keeps them at
`encoder.model.layer.*`. `remap_encoder_keys` moves the names to whatever the
installed transformers builds, and the load is strict, so a weight that does
not fit fails here instead of running half-initialised.
"""

import torch
import torch.nn.functional as F

#: The resolution the model was trained at, and the reference inference uses.
BEN3_SIZE = 1024
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

#: A key only BEN3's state dict has: the multi-hypothesis mask head.
BEN3_SIGNATURE = "seg_head.mask_head.output_conv1.weight"


def is_ben3_state_dict(sd):
    return BEN3_SIGNATURE in sd


def remap_encoder_keys(sd, expected_keys):
    """
    `encoder.layer.N...` -> `encoder.model.layer.N...` when the built model
    expects the latter and not the former; every other key unchanged.
    """
    out = {}
    for key, value in sd.items():
        if key not in expected_keys and key.startswith("encoder."):
            moved = "encoder.model." + key[len("encoder."):]
            if moved in expected_keys:
                out[moved] = value
                continue
        out[key] = value
    return out


def best_mask(pred_masks, scores):
    """
    The candidate each image scores highest, after the sigmoid.

    pred_masks: (B, K, H, W) logits; scores: (B, K). Returns (B, H, W) in 0..1.
    """
    probabilities = torch.sigmoid(pred_masks.float())
    best = scores.float().argmax(dim=1)
    return probabilities[torch.arange(probabilities.shape[0], device=probabilities.device), best]


def preprocess(image, size=BEN3_SIZE):
    """ComfyUI IMAGE (B, H, W, C in 0..1) -> (B, 3, size, size), normalised."""
    pixels = image[..., :3].movedim(-1, 1).float()
    pixels = F.interpolate(pixels, size=(size, size), mode="bicubic", antialias=True, align_corners=False)
    pixels = pixels.clamp(0.0, 1.0)
    mean = torch.tensor(IMAGENET_MEAN, dtype=pixels.dtype, device=pixels.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=pixels.dtype, device=pixels.device).view(1, 3, 1, 1)
    return (pixels - mean) / std


def mask_to_size(mask, height, width):
    """(B, h, w) -> (B, height, width), bilinear, clamped to 0..1."""
    resized = F.interpolate(mask.unsqueeze(1), size=(height, width), mode="bilinear", align_corners=False)
    return resized.squeeze(1).clamp(0.0, 1.0)


class Ben3BackgroundRemoval:
    """The object `RemoveBackground` receives: it only calls `encode_image`."""

    def __init__(self, sd):
        import comfy.model_management
        import comfy.model_patcher

        try:
            from .anymatix_ben3_model import DPTSegmentation
        except ImportError as error:
            raise RuntimeError(
                "BEN3 needs transformers 4.56 or newer (DINOv3ViTModel). "
                f"This engine's transformers cannot build it: {error}"
            ) from error

        self.model = DPTSegmentation()
        sd = remap_encoder_keys(sd, set(self.model.state_dict().keys()))
        self.model.load_state_dict(sd, strict=True)
        self.model.eval()
        self.model.requires_grad_(False)

        self.load_device = comfy.model_management.get_torch_device()
        offload_device = comfy.model_management.unet_offload_device()
        self.patcher = comfy.model_patcher.CoreModelPatcher(
            self.model, load_device=self.load_device, offload_device=offload_device
        )

    def encode_image(self, image, image_size=None):
        """`image_size` is RemoveBackground's `resolution` (ComfyUI 0.49); None is the size the model was trained at."""
        import comfy.model_management

        comfy.model_management.load_model_gpu(self.patcher)
        batch, height, width = image.shape[0], image.shape[1], image.shape[2]
        masks = []
        for index in range(batch):
            pixels = preprocess(image[index:index + 1].to(self.load_device), image_size or BEN3_SIZE)
            with torch.inference_mode():
                # fp16 autocast on CUDA, as the reference inference; full
                # precision elsewhere (MPS and CPU).
                if self.load_device.type == "cuda":
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        pred_masks, scores = self.model(pixels)
                else:
                    pred_masks, scores = self.model(pixels)
            masks.append(mask_to_size(best_mask(pred_masks, scores), height, width))
        mask = torch.cat(masks, dim=0)
        return mask.to(
            device=comfy.model_management.intermediate_device(),
            dtype=comfy.model_management.intermediate_dtype(),
        )
