"""
A CLIP THAT GOES ON FROM ANOTHER ONE, WITHOUT THE LOSS OF A SECOND ENCODE.

An LTX clip continues a video by holding the end of it, unchanged, at the start
of the new clip. The held stretch can come from two places:

- from the FRAMES of the video. Always possible, and a little softer each time:
  every join decodes, compresses and encodes the same picture again;
- from the LATENTS the video was made of. Nothing is encoded twice.

Measured on LTX 2.5 (2026-12-23), four clips one after the other: with frames
the picture loses 15 to 40 % of its fine detail, with latents almost none. How
much the model remembers does not depend on which: it depends on the SECONDS held.
A drawing on a back that turns away and returns was right 0 times out of 3 with
one second held, and 3 out of 3 with almost five, from frames and from latents.

The latents travel INSIDE the video file, in a box of their own at its end that
players skip. So they follow the file to another machine, and any program that
edits or re-encodes the video drops them, which is right: they would no longer be
its last seconds. When they are not there, or do not fit, the frames are used.
"""

import os
import struct
import uuid

# The box's own type. Never reuse it for another layout: change VERSION, or make a new one.
BOX = uuid.uuid5(uuid.NAMESPACE_URL, "https://anymatix.com/box/ending-latents").bytes
VERSION = "1"
ATTRIBUTE = "anymatix_ending_latents"
FRAMES_PER_LATENT = 8
# What a file carries, so also the most a clip holds: asking for more would lose the latents.
MOST_SECONDS = 5.0


def held_frame_count(available, frame_rate, seconds):
    """The most frames of the form 8n + 1 within `seconds` and within what there is."""
    if available < 1:
        raise ValueError("The previous video has no frames.")
    most = min(int(available), max(1, int(round(min(float(seconds), MOST_SECONDS) * float(frame_rate)))))
    return FRAMES_PER_LATENT * ((most - 1) // FRAMES_PER_LATENT) + 1


def latents_for(frames):
    return (frames - 1) // FRAMES_PER_LATENT + 1


def append_box(path, payload):
    """Add the box to a finished mp4/mov. The file is left as it was on failure."""
    size = os.path.getsize(path)
    total = 8 + 16 + len(payload)
    if total >= 2**32:
        raise ValueError("The latents are too large for one box.")
    try:
        with open(path, "r+b") as f:
            f.seek(0, os.SEEK_END)
            f.write(struct.pack(">I4s", total, b"uuid") + BOX + payload)
    except Exception:
        with open(path, "r+b") as f:
            f.truncate(size)
        raise


def read_box(path):
    """The payload of the box, or None. Only headers are read on the way to it."""
    end = os.path.getsize(path)
    at = 0
    with open(path, "rb") as f:
        while at + 8 <= end:
            f.seek(at)
            size, kind = struct.unpack(">I4s", f.read(8))
            header = 8
            if size == 1:
                size, header = struct.unpack(">Q", f.read(8))[0], 16
            elif size == 0:
                size = end - at
            if size < header or at + size > end:
                return None  # not an mp4, or cut short
            if kind == b"uuid" and size >= header + 16 and f.read(16) == BOX:
                return f.read(size - header - 16)
            at += size
    return None


def pack(ending):
    import torch
    from safetensors.torch import save

    tensors = {k: ending[k].to(torch.float16).contiguous().cpu() for k in ("base", "refined") if ending.get(k) is not None}
    return save(tensors, {"version": VERSION, "frames": str(ending["frames"]), "fps": repr(float(ending["fps"]))})


def unpack(payload):
    import json

    from safetensors.torch import load

    (length,) = struct.unpack("<Q", payload[:8])
    meta = json.loads(payload[8 : 8 + length]).get("__metadata__", {})
    if meta.get("version") != VERSION:
        return None
    return {**load(payload), "frames": int(meta["frames"]), "fps": float(meta["fps"])}


def ending_latents(video):
    """What `video` carries, from memory or from its file, or None. Never raises."""
    kept = getattr(video, ATTRIBUTE, None)
    if kept is not None:
        return kept
    try:
        source = video.get_stream_source()
        if not isinstance(source, (str, os.PathLike)):
            return None
        payload = read_box(source)
        return None if payload is None else unpack(payload)
    except Exception as error:
        print(f"Anymatix: the previous video's latents could not be read, its frames are used ({error})")
        return None


def write_ending_latents(video, path, container):
    """Called by the save node on the staged file. Best effort: the video is the output."""
    kept = getattr(video, ATTRIBUTE, None)
    if kept is None or container not in ("mp4", "mov"):
        return False
    try:
        append_box(path, pack(kept))
        return True
    except Exception as error:
        print(f"Anymatix: the video was saved without its ending latents ({error})")
        return False


def matching_tail(ending, which, target_shape, held_frames, total_frames, frame_rate):
    """The latents to hold, or a sentence saying why the frames are used instead."""
    if ending is None:
        return None, "it carries no latents"
    tail = ending.get(which)
    if tail is None:
        return None, f"it carries no {which} latents"
    if ending["frames"] != total_frames or abs(ending["fps"] - frame_rate) > 1e-3:
        return None, "its length or frame rate is not the one it was made with"
    if tuple(tail.shape[:2]) != tuple(target_shape[:2]) or tuple(tail.shape[3:]) != tuple(target_shape[3:]):
        return None, "it was made at another size or by another model"
    need = latents_for(held_frames)
    if tail.shape[2] < need:
        return None, "it carries fewer seconds than asked"
    return tail[:, :, -need:], None


class AnymatixPreviousClip:
    """How much of the previous video the new clip holds, and that stretch of it."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The previous video, at the new clip's size and frame rate."}),
                "frame_rate": ("FLOAT", {"default": 24.0, "min": 0.01, "max": 1000.0, "step": 0.01}),
                "look_back": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 60.0, "step": 0.1, "tooltip": "Seconds. At most this much is held. Never more than 5. A shorter video is held whole."}),
            }
        }

    RETURN_TYPES = ("IMAGE", "INT", "INT", "FLOAT", "FLOAT")
    RETURN_NAMES = ("images", "frames", "extra_frames", "seconds", "seconds_from_end")
    FUNCTION = "measure"
    CATEGORY = "Anymatix"
    DESCRIPTION = "The end of a video, as many frames as a new LTX clip should hold to continue it (8n + 1)."

    def measure(self, images, frame_rate, look_back):
        frames = held_frame_count(images.shape[0], frame_rate, look_back)
        held = frames / float(frame_rate)
        return (images[-frames:], frames, frames - 1, held, -held)


class AnymatixHoldPreviousClip:
    """The end of the previous video, unchanged, at the start of an empty or upscaled latent."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
                "vae": ("VAE",),
                "video": ("VIDEO", {"tooltip": "The previous video as it is, with the latents it may carry."}),
                "images": ("IMAGE", {"tooltip": "The previous video, at the new clip's size and frame rate."}),
                "held_frames": ("INT", {"default": 113, "min": 1, "max": 100000}),
                "frame_rate": ("FLOAT", {"default": 24.0, "min": 0.01, "max": 1000.0, "step": 0.01}),
                "stage": (["base", "refined"], {"default": "base"}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "hold"
    CATEGORY = "Anymatix"
    DESCRIPTION = "Hold the end of a video at the start of an LTX clip: from its own latents when the file carries them, else from its frames."

    def hold(self, latent, vae, video, images, held_frames, frame_rate, stage):
        import torch

        samples = latent["samples"].clone()
        tail, why = matching_tail(ending_latents(video), stage, samples.shape, held_frames, images.shape[0], frame_rate)
        if tail is None:
            import comfy.utils

            print(f"Anymatix: continuing from the previous video's frames ({stage}): {why}")
            _, by_height, by_width = vae.downscale_index_formula
            height, width = samples.shape[3] * by_height, samples.shape[4] * by_width
            pixels = images[-held_frames:]
            if pixels.shape[1:3] != (height, width):
                pixels = comfy.utils.common_upscale(pixels.movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)
            tail = vae.encode(pixels[..., :3])
        else:
            print(f"Anymatix: continuing from the previous video's latents ({stage})")
        held = tail.shape[2]
        if held >= samples.shape[2]:
            raise ValueError("The new clip is not longer than the stretch it holds.")
        samples[:, :, :held] = tail.to(samples)
        mask = torch.ones((samples.shape[0], 1, samples.shape[2], 1, 1), dtype=torch.float32)
        mask[:, :, :held] = 0.0
        return ({**latent, "samples": samples, "noise_mask": mask},)


class AnymatixJoinContinuedClip:
    """
    The previous video followed by what the new clip adds.

    The new clip starts with the stretch it held, so the last frames of the
    previous video exist twice: as they were, and as the new clip decodes them.
    Same picture, slightly different grain and tone, which is what makes a hard cut
    show. The first turns into the second over `blend` frames, before the new part.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "previous": ("IMAGE", {"tooltip": "The previous video, at the new clip's size and frame rate."}),
                "clip": ("IMAGE", {"tooltip": "The whole new clip, with the stretch it holds at its start."}),
                "held_frames": ("INT", {"default": 113, "min": 1, "max": 100000}),
                "blend": ("INT", {"default": 24, "min": 0, "max": 1000}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "join"
    CATEGORY = "Anymatix"
    DESCRIPTION = "Join a video and the LTX clip that continues it, without a visible cut."

    def join(self, previous, clip, held_frames, blend):
        import torch

        if clip.shape[1:3] != previous.shape[1:3]:
            import comfy.utils

            clip = comfy.utils.common_upscale(clip.movedim(-1, 1), previous.shape[2], previous.shape[1], "lanczos", "center").movedim(1, -1)
        clip = clip[..., : previous.shape[-1]].to(previous)
        # The decoder has the least to go on in the first frames it makes: leave those out.
        blend = min(int(blend), int(held_frames) // 2, previous.shape[0])
        joined = torch.cat([previous, clip[held_frames:]], 0)
        if blend > 0:
            weight = (torch.arange(1, blend + 1).to(previous) / (blend + 1)).view(-1, 1, 1, 1)
            end = previous.shape[0]
            joined[end - blend : end] = torch.lerp(previous[-blend:], clip[held_frames - blend : held_frames], weight)
        return (joined,)


class AnymatixKeepEndingLatents:
    """The same video, carrying the latents of its last seconds into the file it is saved to."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VIDEO",),
                "base": ("LATENT", {"tooltip": "The first pass, whose last frame is the video's last frame."}),
                "frame_rate": ("FLOAT", {"default": 24.0, "min": 0.01, "max": 1000.0, "step": 0.01, "tooltip": "The rate the clip was made at."}),
                "look_back": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 60.0, "step": 0.1}),
            },
            "optional": {"refined": ("LATENT", {"tooltip": "The full-size pass."})},
        }

    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    FUNCTION = "keep"
    CATEGORY = "Anymatix"
    DESCRIPTION = "Keep the latents of a video's last seconds in its file, so another clip can continue it without encoding it again."

    def keep(self, video, base, frame_rate, look_back, refined=None):
        parts = video.get_components()
        # Interpolated or retimed: the latents are not this video's frames any more.
        if abs(float(parts.frame_rate) - float(frame_rate)) > 1e-3:
            return (video,)
        frames = int(parts.images.shape[0])
        keep = latents_for(held_frame_count(frames, frame_rate, look_back))
        ending = {"frames": frames, "fps": float(frame_rate)}
        for name, latent in (("base", base), ("refined", refined)):
            if latent is not None:
                ending[name] = latent["samples"][:, :, -keep:].clone()
        carrying = type(video).__new__(type(video))
        carrying.__dict__.update(video.__dict__)
        setattr(carrying, ATTRIBUTE, ending)
        return (carrying,)
