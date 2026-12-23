#!/usr/bin/env python3
"""
QWEN3-TTS IN PLAIN TORCH: what its arithmetic must keep.

A small model with the checkpoint's own config keys and random weights; no
download. (Number for number agreement with the reference package is measured
on the real weights, outside this suite: see the module's header.)

    python3 -m pytest tests/test_qwen_tts_model.py -q
"""
import importlib.util
import os

import pytest

torch = pytest.importorskip("torch")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("anymatix_qwen_tts_model", os.path.join(_ROOT, "anymatix_qwen_tts_model.py"))
qwen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qwen)

_STACK = dict(hidden_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=48, rms_norm_eps=1e-6, rope_theta=1000000, num_hidden_layers=2)


def talker_config(kind="voice_design"):
    return {
        "tts_model_type": kind, "im_start_token_id": 90, "im_end_token_id": 91, "assistant_token_id": 92,
        "tts_pad_token_id": 93, "tts_bos_token_id": 94, "tts_eos_token_id": 95,
        "speaker_encoder_config": {"enc_dim": 32},
        "talker_config": {
            **_STACK, "vocab_size": 80, "text_vocab_size": 900, "text_hidden_size": 40,
            "codec_eos_token_id": 70, "codec_bos_id": 71, "codec_pad_id": 72, "codec_think_id": 73, "codec_nothink_id": 74,
            "codec_think_bos_id": 75, "codec_think_eos_id": 76, "codec_language_id": {"italian": 77},
            "code_predictor_config": {**_STACK, "hidden_size": 24, "vocab_size": 64, "num_code_groups": 4},
        },
    }


@pytest.fixture
def model():
    torch.manual_seed(0)
    return qwen.Qwen3TTS(talker_config()).eval()


@torch.inference_mode()
def test_reading_step_by_step_is_reading_at_once(model):
    x = torch.randn(1, 9, 32)
    stack = model.talker.model
    whole = stack(x, qwen.KeyValueCache(2))
    cache = qwen.KeyValueCache(2)
    steps = [stack(x[:, :5], cache)] + [stack(x[:, i : i + 1], cache) for i in range(5, 9)]
    torch.testing.assert_close(torch.cat(steps, dim=1), whole, atol=1e-5, rtol=1e-4)


@torch.inference_mode()
def test_a_cache_longer_than_a_block_keeps_what_it_held(model, monkeypatch):
    monkeypatch.setattr(qwen.KeyValueCache, "BLOCK", 4)
    x = torch.randn(1, 11, 32)
    cache = qwen.KeyValueCache(2)
    steps = torch.cat([model.talker.model(x[:, i : i + 1], cache) for i in range(11)], dim=1)
    torch.testing.assert_close(steps, model.talker.model(x, qwen.KeyValueCache(2)), atol=1e-5, rtol=1e-4)


@torch.inference_mode()
def test_one_seed_is_one_take(model):
    prompt, pad = model.prompt([1, 2, 3], language="italian", description_ids=[4, 5])

    def take(seed):
        try:
            return model.speak(prompt, pad, seed, 400)
        except qwen.SpeechNeverEnded:
            pytest.fail("a random model ends within 400 frames")

    first = take(7)
    assert first.shape[1] == 4 and first.shape[0] >= 2
    assert first.max() < 64  # sounds only, never a special code
    assert torch.equal(first, take(7))
    assert not torch.equal(first, take(8))


@torch.inference_mode()
def test_speech_that_never_ends_is_an_error_not_an_endless_run(model, monkeypatch):
    prompt, pad = model.prompt([1], language=None)
    head = model.talker.codec_head
    monkeypatch.setattr(head, "forward", lambda x: torch.nn.functional.linear(x, head.weight).index_fill(-1, torch.tensor([70]), -1e9))
    counted = []
    with pytest.raises(qwen.SpeechNeverEnded):
        model.speak(prompt, pad, 0, 6, on_frame=counted.append)
    assert counted == [1, 2, 3, 4, 5, 6]


@torch.inference_mode()
def test_the_prompt_holds_the_description_the_language_the_voice_and_the_sample():
    model = qwen.Qwen3TTS(talker_config("base")).eval()
    length = lambda **k: model.prompt([1, 2, 3], **k)[0].shape[1]
    # 3 of role, 3 tags, bos, 3 of text, eos, codec bos
    assert length(language=None) == 12
    assert length(language="italian") == 13
    assert length(language="italian", description_ids=[4, 5]) == 13 + 2 + 5
    speaker = model.speaker(torch.randn(24000))
    assert speaker.shape == (1, 32)
    assert length(language="italian", speaker=speaker) == 14
    codes = torch.zeros(6, 4, dtype=torch.long)
    assert length(language="italian", speaker=speaker, sample_ids=[8, 9], sample_codes=codes) == 14 + 2 + 6


def test_only_the_cloning_model_reads_a_voice(model):
    assert not hasattr(model, "speaker_encoder")


def test_top_k_and_top_p_leave_only_the_likely():
    logits = torch.tensor([0.0, 3.0, 2.0, 1.0])
    against = torch.tensor([100.0, 0.0, 1.5, 0.0])  # noise that favours an unlikely token
    assert int(qwen.sample(logits, against, 1.0, 0, 1.0)) == 0
    assert int(qwen.sample(logits, against, 1.0, 2, 1.0)) == 2
    assert int(qwen.sample(logits, against, 1.0, 0, 0.5)) == 1


def test_the_mel_filterbank_is_librosas():
    librosa = pytest.importorskip("librosa")
    ours = qwen.mel_filterbank(513, 128, 24000)
    theirs = torch.from_numpy(librosa.filters.mel(sr=24000, n_fft=1024, n_mels=128, fmin=0, fmax=12000)).float()
    torch.testing.assert_close(ours, theirs, atol=1e-7, rtol=1e-4)


def codec_config():
    stack = dict(hidden_size=32, num_attention_heads=4, num_key_value_heads=4, head_dim=8, intermediate_size=48, num_hidden_layers=1, rope_theta=10000)
    return {
        "encoder_valid_num_quantizers": 4,
        "decoder_config": {**stack, "rms_norm_eps": 1e-5, "sliding_window": 72, "latent_dim": 48, "codebook_dim": 16, "codebook_size": 64, "num_quantizers": 4, "decoder_dim": 32, "upsample_rates": [8, 5, 4, 3], "upsampling_ratios": [2, 2]},
        "encoder_config": {**stack, "norm_eps": 1e-5, "sliding_window": 250, "audio_channels": 1, "codebook_dim": 8, "codebook_size": 64, "num_filters": 4, "kernel_size": 7, "last_kernel_size": 3, "num_quantizers": 6, "num_semantic_quantizers": 1, "upsampling_ratios": [8, 6, 5, 4]},
    }


@torch.inference_mode()
def test_the_codec_keeps_time():
    codec = qwen.SpeechCodec(codec_config()).eval()
    # A frame is 1920 samples, and a last piece of a frame counts as one.
    assert codec.encoder(torch.randn(1920 * 7)).shape == (7, 4)
    assert codec.encoder(torch.randn(1920 * 7 + 1)).shape == (8, 4)
    for frames in (1, 7, qwen.Decoder.CHUNK + 40):
        assert codec.decoder(torch.randint(0, 64, (frames, 4))).shape == (frames * 1920,)
