"""
Continuing a video from its own latents: they travel inside the mp4, survive the
label the save node adds after them, and are used only when they are certainly
the last seconds of the video they came with. In every other case the frames are.
"""

import importlib.util
import os
import struct
from types import SimpleNamespace

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SPEC = importlib.util.spec_from_file_location(
    "anymatix_continue_video", os.path.join(_HERE, "..", "anymatix_continue_video.py")
)
m = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(m)


def box(kind, payload):
    return struct.pack(">I4s", 8 + len(payload), kind) + payload


@pytest.fixture
def mp4(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(box(b"ftyp", b"isom") + box(b"moov", b"m" * 40) + box(b"mdat", b"d" * 100))
    return str(path)


@pytest.mark.parametrize(
    "available,rate,seconds,expected",
    [(121, 24, 5, 113), (120, 24, 5, 113), (49, 24, 5, 49), (50, 24, 5, 49), (3, 24, 5, 1), (500, 24, 1, 17), (500, 30, 5, 145), (500, 24, 20, 113)],
)
def test_holds_8n_plus_1_frames_and_never_more_than_there_are(available, rate, seconds, expected):
    assert m.held_frame_count(available, rate, seconds) == expected


def test_an_empty_video_is_refused():
    with pytest.raises(ValueError):
        m.held_frame_count(0, 24, 5)


def test_a_box_is_found_again_with_others_after_it(mp4):
    before = open(mp4, "rb").read()
    m.append_box(mp4, b"payload")
    with open(mp4, "ab") as f:
        f.write(box(b"uuid", b"x" * 16 + b"the label"))
    assert m.read_box(mp4) == b"payload"
    assert open(mp4, "rb").read().startswith(before)


def test_no_box_a_cut_file_and_a_file_that_is_no_mp4_are_just_none(mp4, tmp_path):
    assert m.read_box(mp4) is None
    m.append_box(mp4, b"payload" * 10)
    data = open(mp4, "rb").read()
    (tmp_path / "cut.mp4").write_bytes(data[:-5])
    assert m.read_box(str(tmp_path / "cut.mp4")) is None
    (tmp_path / "note.txt").write_bytes(b"\x00\x00\x00\x00hello, this is no video")
    assert m.read_box(str(tmp_path / "note.txt")) is None


def test_an_unreadable_file_falls_back_to_the_frames(mp4):
    m.append_box(mp4, b"\x05\x00\x00\x00\x00\x00\x00\x00junk!")
    assert m.ending_latents(SimpleNamespace(get_stream_source=lambda: mp4)) is None
    assert m.ending_latents(SimpleNamespace()) is None


class TestWithTorch:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")

    def ending(self, latents=15, frames=121, fps=24.0):
        t = self.torch
        return {"base": t.randn(1, 128, latents, 4, 4), "refined": t.randn(1, 128, latents, 8, 8), "frames": frames, "fps": fps}

    def test_they_come_back_from_the_file(self, mp4):
        kept = self.ending()
        assert m.write_ending_latents(SimpleNamespace(**{m.ATTRIBUTE: kept}), mp4, "mp4")
        back = m.ending_latents(SimpleNamespace(get_stream_source=lambda: mp4))
        assert back["frames"] == 121 and back["fps"] == 24.0
        assert self.torch.allclose(back["refined"].float(), kept["refined"], atol=1e-2)

    def test_a_video_without_latents_and_other_containers_are_left_alone(self, mp4):
        before = open(mp4, "rb").read()
        assert not m.write_ending_latents(SimpleNamespace(), mp4, "mp4")
        assert not m.write_ending_latents(SimpleNamespace(**{m.ATTRIBUTE: self.ending()}), mp4, "mkv")
        assert open(mp4, "rb").read() == before

    def test_used_only_when_they_are_this_videos_last_seconds(self):
        kept = self.ending()
        target = (1, 128, 30, 8, 8)
        tail, why = m.matching_tail(kept, "refined", target, 113, 121, 24.0)
        assert why is None and tail.shape[2] == 15
        tail, _ = m.matching_tail(kept, "refined", target, 25, 121, 24.0)
        assert self.torch.equal(tail, kept["refined"][:, :, -4:])
        for args in [
            (None, "refined", target, 113, 121, 24.0),
            (kept, "refined", target, 113, 120, 24.0),
            (kept, "refined", target, 113, 121, 25.0),
            (kept, "refined", (1, 128, 30, 8, 9), 113, 121, 24.0),
            (kept, "refined", (1, 16, 30, 8, 8), 113, 121, 24.0),
            (kept, "refined", target, 121, 121, 24.0),
            ({**kept, "refined": None}, "refined", target, 113, 121, 24.0),
        ]:
            tail, why = m.matching_tail(*args)
            assert tail is None and why

    def test_hold_takes_latents_when_they_fit_and_encodes_frames_when_not(self):
        t = self.torch
        kept = self.ending()
        images = t.zeros(121, 256, 256, 3)
        encoded = []

        def encode(pixels):
            encoded.append(pixels.shape)
            return t.ones(1, 128, (pixels.shape[0] - 1) // 8 + 1, 8, 8)

        vae = SimpleNamespace(downscale_index_formula=(None, 32, 32), encode=encode)
        latent = {"samples": t.zeros(1, 128, 30, 8, 8)}
        node = m.AnymatixHoldPreviousClip()
        (out,) = node.hold(latent, vae, SimpleNamespace(**{m.ATTRIBUTE: kept}), images, 113, 24.0, "refined")
        assert not encoded and t.equal(out["samples"][:, :, :15], kept["refined"])
        assert out["noise_mask"][0, 0, :, 0, 0].tolist() == [0.0] * 15 + [1.0] * 15
        pytest.importorskip("comfy.utils")
        (out,) = node.hold(latent, vae, SimpleNamespace(), images, 113, 24.0, "refined")
        assert encoded == [(113, 256, 256, 3)] and out["samples"][:, :, :15].min() == 1

    def test_an_interpolated_video_carries_nothing(self):
        t = self.torch

        class Video:
            def __init__(self, rate):
                self.parts = SimpleNamespace(images=t.zeros(121, 8, 8, 3), frame_rate=rate)

            def get_components(self):
                return self.parts

        base = {"samples": t.randn(1, 128, 16, 4, 4)}
        plain = Video(24)
        (kept,) = m.AnymatixKeepEndingLatents().keep(plain, base, 24.0, 5.0)
        assert getattr(kept, m.ATTRIBUTE)["base"].shape[2] == 15
        assert not hasattr(plain, m.ATTRIBUTE)
        (kept,) = m.AnymatixKeepEndingLatents().keep(Video(48), base, 24.0, 5.0)
        assert not hasattr(kept, m.ATTRIBUTE)

    def test_the_join_fades_between_two_versions_of_the_same_frames(self):
        t = self.torch
        previous, clip = t.zeros(121, 8, 8, 3), t.ones(233, 8, 8, 3)
        (out,) = m.AnymatixJoinContinuedClip().join(previous, clip, 113, 24)
        level = out[:, 0, 0, 0]
        assert out.shape[0] == 121 + 120
        assert level[:97].max() == 0 and level[121:].min() == 1
        steps = level[96:122].diff()
        assert steps.min() > 0 and steps.max() < 0.05
        assert previous.max() == 0  # the input is another node's cached output

    @pytest.mark.parametrize("held,blend,length", [(1, 24, 3), (9, 24, 9), (113, 0, 121)])
    def test_a_very_short_previous_video_still_joins(self, held, blend, length):
        t = self.torch
        (out,) = m.AnymatixJoinContinuedClip().join(t.zeros(length, 8, 8, 3), t.ones(held + 16, 8, 8, 3), held, blend)
        assert out.shape[0] == length + 16 and out[length:].min() == 1 and out[0].max() == 0
