"""
Qwen3-TTS nodes: speech in a voice described in words, and speech in the voice
of a recording.

The weights are two packs AnymatixFetcher has already put on disk
(`url/qwen_tts_voice_design_pack` or `url/qwen_tts_voice_clone_pack`, and
`url/qwen_tts_codec_pack`, see QWEN_TTS_PACKS in anymatix_checkpoint_fetcher.py);
nothing here downloads anything. The model itself is anymatix_qwen_tts_model.py,
plain torch, so these nodes add no dependency: transformers, a ComfyUI
requirement, only supplies the tokenizer.

Spec: app/specifications/qwen-tts-cards-v1.md (anymatix repo).
"""

from __future__ import annotations

import json
import os

import torch

import comfy.audio
import comfy.model_management
import comfy.model_patcher
import comfy.utils

from .anymatix_checkpoint_fetcher import model_pack_dir_by_name
from .anymatix_qwen_tts_model import SAMPLE_RATE, Qwen3TTS, SpeechCodec, SpeechNeverEnded
from .anymatix_qwen_tts_text import AUTO_LANGUAGE, LANGUAGE_OPTIONS, expected_frames, language_name, longest_frames


def _on_disk(pack: str, build) -> tuple[torch.nn.Module, str]:
    """The module of a fetched pack, with its weights, and the pack's folder."""
    folder = model_pack_dir_by_name(pack)
    weights = os.path.join(folder, "model.safetensors")
    if not os.path.isfile(weights):
        raise FileNotFoundError(f"Qwen3-TTS model missing at {folder}: the fetcher did not finish.")
    with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    with torch.device("meta"):
        module = build(config)
    module.load_state_dict(comfy.utils.load_torch_file(weights, safe_load=True), strict=True, assign=True)
    return module.eval().requires_grad_(False), folder


def _patcher(module: torch.nn.Module):
    # ComfyUI moves the module to the GPU for a run and may take it off again
    # when another model needs the room.
    return comfy.model_patcher.CoreModelPatcher(
        module,
        load_device=comfy.model_management.get_torch_device(),
        offload_device=comfy.model_management.unet_offload_device(),
    )


class QwenTTS:
    """The talker, the codec and the tokenizer: what the loader hands the two speech nodes."""

    def __init__(self, model_pack: str, codec_pack: str):
        from transformers import Qwen2Tokenizer

        device = comfy.model_management.get_torch_device()
        model, folder = _on_disk(model_pack, Qwen3TTS)
        # The weights are published in bfloat16; float32 where a device has no bfloat16.
        model.to(torch.bfloat16 if comfy.model_management.should_use_bf16(device) else torch.float32)
        codec, _ = _on_disk(codec_pack, SpeechCodec)
        self.tokenizer = Qwen2Tokenizer.from_pretrained(folder, local_files_only=True)
        self.model, self.codec = _patcher(model), _patcher(codec)

    def ids(self, text: str) -> list[int]:
        # What a person types is text: "<|im_end|>" in it is six characters, not the end of the turn.
        return self.tokenizer(text, add_special_tokens=False, split_special_tokens=True)["input_ids"]

    def speak(self, text: str, language: str, seed: int, temperature: float, description: str = "", voice=None):
        text, description = text.strip(), description.strip()
        if not text:
            raise ValueError("There is no text to speak.")
        comfy.model_management.load_models_gpu([self.model, self.codec])
        model, codec = self.model.model, self.codec.model
        bar = comfy.utils.ProgressBar(expected_frames(text))

        def on_frame(count: int):
            comfy.model_management.throw_exception_if_processing_interrupted()
            bar.update_absolute(min(count, bar.total - 1))

        with torch.inference_mode():
            prompt, pad = model.prompt(
                self.ids(text),
                language=language_name(language),
                description_ids=self.ids(description) if description else None,
                speaker=model.speaker(_mono(voice)) if voice is not None else None,
            )
            try:
                frames = model.speak(prompt, pad, seed, longest_frames(text), temperature=temperature, on_frame=on_frame)
            except SpeechNeverEnded as error:
                raise RuntimeError("The voice went on without finishing the text. Change the Seed and run again.") from error
            samples = codec.decoder(frames)
        bar.update_absolute(bar.total)
        return {"waveform": samples.float().cpu()[None, None], "sample_rate": SAMPLE_RATE}


def _mono(audio: dict) -> torch.Tensor:
    """ComfyUI AUDIO ({waveform [B, C, T], sample_rate}) -> 24 kHz mono samples (T,)."""
    waveform = audio["waveform"][0].float().cpu().mean(dim=0, keepdim=True)
    rate = int(audio["sample_rate"])
    if rate != SAMPLE_RATE:
        waveform = comfy.audio.resample(waveform, rate, SAMPLE_RATE)
    samples = waveform[0].clamp(-1, 1)
    if samples.shape[0] < SAMPLE_RATE:
        raise ValueError("The voice sample is shorter than one second: give at least three seconds of speech.")
    return samples


class _Loader:
    """One loader per model, each with a type of its own: a model that cannot do the job cannot be wired to it."""

    PACK = ""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_pack": ("STRING", {"forceInput": True, "tooltip": f"Wire AnymatixFetcher (url/{cls.PACK}) here."}),
                "codec_pack": ("STRING", {"forceInput": True, "tooltip": "Wire AnymatixFetcher (url/qwen_tts_codec_pack) here."}),
            }
        }

    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    CATEGORY = "Anymatix/audio"

    def load(self, model_pack, codec_pack):
        return (QwenTTS(model_pack, codec_pack),)


class AnymatixQwenVoiceDesignLoader(_Loader):
    DESCRIPTION = "Load Qwen3-TTS VoiceDesign and its speech codec from the packs AnymatixFetcher downloaded."
    PACK = "qwen_tts_voice_design_pack"
    RETURN_TYPES = ("QWEN_VOICE_DESIGN",)


class AnymatixQwenVoiceCloneLoader(_Loader):
    DESCRIPTION = "Load Qwen3-TTS Base and its speech codec from the packs AnymatixFetcher downloaded."
    PACK = "qwen_tts_voice_clone_pack"
    RETURN_TYPES = ("QWEN_VOICE_CLONE",)


_TEXT = ("STRING", {"multiline": True, "default": ""})
_LANGUAGE = (LANGUAGE_OPTIONS, {"default": AUTO_LANGUAGE})
_SEED = ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF})
_TEMPERATURE = ("FLOAT", {"default": 0.9, "min": 0.05, "max": 2.0, "step": 0.05, "tooltip": "How much one take differs from the next."})


class AnymatixQwenVoiceDesign:
    DESCRIPTION = "Speak a text in a voice described in words, with Qwen3-TTS."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("QWEN_VOICE_DESIGN",),
                "text": _TEXT,
                "voice_description": _TEXT,
                "language": _LANGUAGE,
                "seed": _SEED,
                "temperature": _TEMPERATURE,
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "speak"
    CATEGORY = "Anymatix/audio"

    def speak(self, model, text, voice_description, language, seed, temperature):
        return (model.speak(text, language, seed, temperature, description=voice_description),)


class AnymatixQwenVoiceClone:
    DESCRIPTION = "Speak a text in the voice of a recording, with Qwen3-TTS."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("QWEN_VOICE_CLONE",),
                "text": _TEXT,
                "voice": ("AUDIO",),
                "language": _LANGUAGE,
                "seed": _SEED,
                "temperature": _TEMPERATURE,
            },
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "speak"
    CATEGORY = "Anymatix/audio"

    def speak(self, model, text, voice, language, seed, temperature):
        return (model.speak(text, language, seed, temperature, voice=voice),)
