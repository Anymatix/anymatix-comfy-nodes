"""
ANY NUMBER OF LTX KEYFRAMES, EACH AT ITS OWN FRAME, IN ONE NODE.

`AnymatixAddGuides` is ComfyUI's `LTXVAddGuide` applied once per keyframe, in
order, to the same conditioning and latent. The keyframes arrive as ONE input:
a JSON list of pairs, `[{"image": "<file in input/>", "frame": 18}, ...]`.

Why a list of pairs and not N inputs: KJNodes' `LTXVAddGuideMulti` stops at a
fixed count (its dynamic combo) and a card had to bind every place of it. A
Final Cut timeline has as many cuts as it has (Franco's sh010: 19 on one shot).
The pair is the record the app will one day type; until then the app builds
the list at compile time (`KeyframePairs`) from the card's picture collection
and its list of frames, so neither the node nor the list changes when it does.

Why the images are file names: the app uploads every picture of a collection
to ComfyUI's input folder under `<hash>.<ext>` before the run, the same files
a `LoadImage` would read; this node reads them with `LoadImage` itself, so a
keyframe is loaded exactly as a picture input is.

A pair MAY carry its own guide strength, `{"image": ..., "frame": 18,
"strength": 0.6}`: that key is guided with it, and a pair without one takes the
node's own `strength` input, the card's guide strength. The app writes the
field only for a key that has one (records-named-types-timeline-v1 §3), so a
list with no per-key strength is the same bytes it always was. Nothing is
computed between keys: each guide carries only its own value.

Each pair keeps its exact frame. `LTXVAddGuide.get_latent_index` snaps a
frame only for a multi-frame guide; a still lands where the timeline put it.

`img_compression` is ComfyUI's `LTXVPreprocess` applied to every keyframe before
it becomes a guide, as ComfyUI's own LTX templates do (18 in "First & Last Frame
to Video (LTX-2.5)"). Measured on shot sh010 (cartoon, keys 0261->0278, 6 seeds):
skipping it, together with the card's other departures from that template, made
in-between frames melt in 4 seeds of 6 instead of 1. 0 passes the picture through.
"""

import json
import math


def parse_keyframes(text):
    """The keys, checked: a non-empty list of {"image": str, "frame": int,
    "strength"?: number}, as (image, frame, strength) triples. `strength` is
    None when the pair carries none; the caller falls back to its own."""
    try:
        pairs = json.loads(text)
    except (TypeError, ValueError) as error:
        raise ValueError(f"keyframes is not JSON: {error}") from error
    if not isinstance(pairs, list) or len(pairs) == 0:
        raise ValueError("keyframes must be a non-empty list of {image, frame} pairs")
    out = []
    for position, pair in enumerate(pairs, start=1):
        if not isinstance(pair, dict):
            raise ValueError(f"keyframe {position} is not an {{image, frame}} pair")
        image = pair.get("image")
        frame = pair.get("frame")
        if not isinstance(image, str) or image == "":
            raise ValueError(f"keyframe {position} names no image")
        if isinstance(frame, bool) or not isinstance(frame, int):
            raise ValueError(f"keyframe {position}'s frame is not a whole number: {frame!r}")
        strength = None
        if "strength" in pair:
            strength = pair["strength"]
            if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not math.isfinite(strength):
                raise ValueError(f"keyframe {position}'s strength is not a number: {strength!r}")
            strength = float(strength)
        out.append((image, frame, strength))
    return out


def _result(output):
    """`LTXVAddGuide.execute` returns an `io.NodeOutput` (V3) or a tuple (V1)."""
    values = getattr(output, "result", output)
    return values[0], values[1], values[2]


class AnymatixAddGuides:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "vae": ("VAE",),
                "latent": ("LATENT",),
                "keyframes": ("STRING", {"default": "[]", "multiline": True}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}),
            },
            "optional": {
                "img_compression": ("INT", {"default": 0, "min": 0, "max": 100}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "negative", "latent")
    FUNCTION = "add"
    CATEGORY = "Anymatix"

    def add(self, positive, negative, vae, latent, keyframes, strength, img_compression=0):
        from comfy_extras.nodes_lt import LTXVAddGuide, LTXVPreprocess
        from nodes import LoadImage

        loader = LoadImage()
        for image_name, frame, key_strength in parse_keyframes(keyframes):
            image = loader.load_image(image_name)[0]
            if img_compression > 0:
                image = getattr(LTXVPreprocess.execute(image=image, img_compression=img_compression), "result", None)[0]
            positive, negative, latent = _result(
                LTXVAddGuide.execute(
                    positive=positive,
                    negative=negative,
                    vae=vae,
                    latent=latent,
                    image=image,
                    frame_idx=frame,
                    strength=strength if key_strength is None else key_strength,
                )
            )
        return (positive, negative, latent)

    @classmethod
    def VALIDATE_INPUTS(cls, keyframes):
        import folder_paths

        try:
            pairs = parse_keyframes(keyframes)
        except ValueError as error:
            return str(error)
        for image_name, _frame, _strength in pairs:
            if not folder_paths.exists_annotated_filepath(image_name):
                return f"keyframe picture not on the machine: {image_name}"
        return True


def every_frames(every, image_count, pixel_frames):
    """The frames a guide lands on when one is taken every `every` frames:
    every, 2*every, ... while the frame exists both in the source (`image_count`
    pictures) and in the clip (`pixel_frames`). Frame 0 is left out: the card
    puts the first frame in place itself (LTXVImgToVideoInplace), as the
    two-stage LTX templates do."""
    if isinstance(every, bool) or not isinstance(every, int) or every < 1:
        raise ValueError(f"every must be a whole number of frames, 1 or more: {every!r}")
    last = min(image_count, pixel_frames) - 1
    return list(range(every, last + 1, every))


class AnymatixAddGuidesEvery:
    """
    A KEYFRAME EVERY N FRAMES, TAKEN FROM A VIDEO.

    The dubbing card (Dub a Video) re-renders a speaker with LTX 2.5 and holds
    the take to the source video by guiding one of its frames every N (24 by
    default: one a second) in both passes. How many guides that is depends on
    the length of the source, so a fixed chain of `LTXVAddGuide` nodes cannot
    express it, and `AnymatixAddGuides` reads files from ComfyUI's input folder,
    not frames of a batch. This node is `LTXVAddGuide` applied once per frame
    `every`, `2*every`, ... of `images`, each at the same frame of the clip.

    The clip's length is read from `latent` BEFORE the first guide (guides
    append latent frames, ComfyUI's `get_keyframe_idxs` counts them), and a
    source frame past the clip's end, or a clip frame past the source's end,
    gets no guide.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "vae": ("VAE",),
                "latent": ("LATENT",),
                "images": ("IMAGE",),
                "every": ("INT", {"default": 24, "min": 1, "max": 9999}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}),
            },
            "optional": {
                "img_compression": ("INT", {"default": 0, "min": 0, "max": 100}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "negative", "latent")
    FUNCTION = "add"
    CATEGORY = "Anymatix"

    def add(self, positive, negative, vae, latent, images, every, strength, img_compression=0):
        from comfy_extras.nodes_lt import LTXVAddGuide, LTXVPreprocess, get_keyframe_idxs

        shape = latent["samples"].shape
        _, guides_already = get_keyframe_idxs(positive, shape)
        time_scale = vae.downscale_index_formula[0]
        pixel_frames = (shape[2] - guides_already - 1) * time_scale + 1
        for frame in every_frames(every, images.shape[0], pixel_frames):
            image = images[frame : frame + 1]
            if img_compression > 0:
                image = getattr(LTXVPreprocess.execute(image=image, img_compression=img_compression), "result", None)[0]
            positive, negative, latent = _result(
                LTXVAddGuide.execute(
                    positive=positive,
                    negative=negative,
                    vae=vae,
                    latent=latent,
                    image=image,
                    frame_idx=frame,
                    strength=strength,
                )
            )
        return (positive, negative, latent)
