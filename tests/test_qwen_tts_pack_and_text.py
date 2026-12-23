#!/usr/bin/env python3
"""
QWEN3-TTS: ITS PACKS ARE FETCHED AT A PINNED REVISION, THE CODEC ONCE, AND THE
LANGUAGES AND TIME LIMITS OF A TEXT ARE THE MODEL'S OWN.

The fetcher module imports ComfyUI, so its pack table and url builder are
lifted from the source by `ast` (as in test_whisper_pack_and_text.py).

    python3 -m pytest tests/test_qwen_tts_pack_and_text.py -q
"""
import ast
import importlib.util
import os
import re

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_FETCHER = os.path.join(_ROOT, "anymatix_checkpoint_fetcher.py")
_NAMES = (
    "_CHATTERBOX_HF_PACK_RE", "_chatterbox_pack_file_url", "CHATTERBOX_PACKS", "WHISPER_PACKS",
    "_QWEN_TTS_TALKER_FILES", "QWEN_TTS_PACKS", "MODEL_PACKS", "dirmap",
)


def _lift():
    with open(_FETCHER, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read())
    wanted = [
        node
        for node in tree.body
        if (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in _NAMES for t in node.targets))
        or (isinstance(node, ast.FunctionDef) and node.name in _NAMES)
    ]
    namespace = {"re": re}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), _FETCHER, "exec"), namespace)
    return namespace


NS = _lift()
_spec = importlib.util.spec_from_file_location("anymatix_qwen_tts_text", os.path.join(_ROOT, "anymatix_qwen_tts_text.py"))
text = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(text)

PACKS = NS["QWEN_TTS_PACKS"]
SHIPPED = "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign/resolve/5ecdb67327fd37bb2e042aab12ff7391903235d3"


@pytest.mark.parametrize("pack", sorted(PACKS))
def test_each_pack_is_a_fetcher_type_with_its_weights_and_config(pack):
    assert NS["MODEL_PACKS"][pack] is PACKS[pack]
    assert NS["dirmap"][pack] == pack
    assert {"model.safetensors", "config.json"} <= set(PACKS[pack]["files"])
    for name in PACKS[pack]["files"]:
        assert NS["_chatterbox_pack_file_url"](SHIPPED, name) == f"{SHIPPED}/{name}"


def test_packs_do_not_share_a_folder_or_a_name():
    every = NS["MODEL_PACKS"].values()
    assert len({spec["name"] for spec in every}) == len(every)
    assert len({spec["subdir"] for spec in every}) == len(every)


def test_the_codec_is_a_pack_of_its_own_so_it_is_downloaded_once():
    for pack in ("qwen_tts_voice_design_pack", "qwen_tts_voice_clone_pack"):
        assert not [f for f in PACKS[pack]["files"] if "speech_tokenizer" in f]


def test_language_options_are_the_checkpoints_ten():
    assert text.LANGUAGE_OPTIONS[0] == text.AUTO_LANGUAGE and len(text.LANGUAGE_OPTIONS) == 11
    assert text.language_name(text.AUTO_LANGUAGE) is None
    assert text.language_name("Italian") == "italian"


@pytest.mark.parametrize("option", ["italian", "Klingon", ""])
def test_an_unknown_language_is_refused(option):
    with pytest.raises(ValueError):
        text.language_name(option)


def test_a_runaway_is_stopped_well_after_any_real_reading():
    sentence = "The lighthouse keeper counted seventeen boats before the storm reached the harbour."
    assert 60 < text.expected_frames(sentence) < 90
    assert text.longest_frames(sentence) > 5 * text.expected_frames(sentence)
    # Eight characters of Chinese take longer than eight letters.
    assert text.expected_frames("今天天气真的很好") > 2 * text.expected_frames("abcdefgh")
    # One word still has room for a slow voice.
    assert text.longest_frames("Hi") >= 125
