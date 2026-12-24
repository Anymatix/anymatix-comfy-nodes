"""
A new sound for a video: the clip is read without holding it as pictures, and
the finished file carries the original picture stream, packet for packet.
"""

import gc
import importlib
import os
import subprocess
import sys
import types

import pytest

np = pytest.importorskip("numpy")
av = pytest.importorskip("av")
torch = pytest.importorskip("torch")
imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


@pytest.fixture()
def pack(tmp_path, monkeypatch):
    """The pack's modules as a package, with ComfyUI's folders in a temporary place."""
    package = types.ModuleType("video_sound_pack")
    package.__path__ = [_ROOT]
    folders = types.ModuleType("folder_paths")
    folders.get_temp_directory = lambda: str(tmp_path / "temp")
    folders.get_output_directory = lambda: str(tmp_path / "output")
    monkeypatch.setitem(sys.modules, "video_sound_pack", package)
    monkeypatch.setitem(sys.modules, "folder_paths", folders)
    yield types.SimpleNamespace(
        sound=importlib.import_module("video_sound_pack.anymatix_video_sound"),
        save=importlib.import_module("video_sound_pack.anymatix_save_animated_mp4"),
    )
    for name in [n for n in sys.modules if n.startswith("video_sound_pack")]:
        del sys.modules[name]


def ffmpeg(*args):
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", *map(str, args)], check=True)


def clip(path, seconds=2, rate=30, size="320x180", extra=(), sound=False):
    """Black on the left, white on the right, so that a turned picture shows it."""
    picture = f"color=black:s={size}:r={rate}:d={seconds},drawbox=x=iw/2:w=iw/2:h=ih:color=white:t=fill"
    tone = ["-f", "lavfi", "-i", f"sine=440:d={seconds}"] if sound else []
    ffmpeg("-f", "lavfi", "-i", picture, *tone, *(extra or ["-c:v", "libx264", "-pix_fmt", "yuv420p"]), path)
    return str(path)


def tone(seconds, rate=48000):
    t = torch.arange(int(seconds * rate)) / rate
    return {"waveform": torch.stack([torch.sin(t * 6000), torch.sin(t * 5000)])[None] * 0.3, "sample_rate": rate}


def packets(path):
    """The picture's packets: the bytes, and when each is shown, counted from the first."""
    with av.open(path) as container:
        stream = container.streams.video[0]
        found = [(p.pts * stream.time_base, bytes(p)) for p in container.demux(stream) if p.pts is not None]
    first = min(at for at, _ in found)
    return [(round(float(at - first), 4), data) for at, data in found]


def video(path):
    return types.SimpleNamespace(get_stream_source=lambda: path, get_active_trim_window=lambda: (0.0, 0.0))


def test_each_time_takes_the_frame_shown_nearest_to_it(pack):
    frames = [(0.0, "a"), (0.1, "b"), (0.2, "c"), (1.0, "d")]
    assert list(pack.sound.frames_at(iter(frames), [0.0, 0.04, 0.11, 0.55, 0.65, 2.0])) == [
        (0, "a"), (1, "a"), (2, "b"), (3, "c"), (4, "d"), (5, "d"),
    ]


def test_the_clip_is_read_two_frames_at_a_time(pack):
    alive = []

    class Frame:
        def __init__(self):
            alive.append(1)

        def __del__(self):
            alive.pop()

    most = 0
    for _ in pack.sound.frames_at(((i / 60, Frame()) for i in range(600)), [i / 24 for i in range(240)]):
        most = max(most, len(alive))
    assert most <= 3


@pytest.mark.parametrize("seconds,rate,count", [(2, 30, 49), (5, 16, 73), (2, 60, 49)])
def test_the_pictures_are_few_small_and_the_length_is_the_files(pack, tmp_path, seconds, rate, count):
    source = clip(tmp_path / "in.mp4", seconds, rate)
    images, frames, shown, length = pack.sound.AnymatixWatchVideo().watch(video(source), 24.0, 8, 1, 9, 0.02, 32)
    assert (frames, tuple(images.shape)) == (count, (count, 96, 192, 3))
    assert length == pytest.approx(seconds, abs=0.01)
    assert shown == pytest.approx(count / length)
    assert images[:, :, :80].max() < 0.1 and images[:, :, -80:].min() > 0.9


def test_an_upright_phone_clip_is_watched_upright_and_stays_upright(pack, tmp_path):
    flat = clip(tmp_path / "flat.mp4")
    source = str(tmp_path / "upright.mp4")
    ffmpeg("-display_rotation", "90", "-i", flat, "-c", "copy", source)
    images, *_ = pack.sound.AnymatixWatchVideo().watch(video(source), 24.0, 8, 1, 9, 0.02, 32)
    assert tuple(images.shape[1:3]) == (192, 96)
    top, bottom = images[0, :80].mean(), images[0, -80:].mean()
    assert {round(float(top)), round(float(bottom))} == {0, 1}

    result = str(tmp_path / "out.mp4")
    pack.sound.join(FFMPEG, source, tone(2), result)
    turns = []
    for path in (source, result):
        with av.open(path) as container:
            turns.append(next(container.decode(video=0)).rotation)
    assert turns[0] == turns[1] != 0


def test_the_picture_is_copied_and_the_old_sound_is_gone(pack, tmp_path):
    source = clip(tmp_path / "in.mp4", sound=True)
    result = str(tmp_path / "out.mp4")
    pack.sound.join(FFMPEG, source, tone(2), result)
    assert packets(result) == packets(source)
    with av.open(result) as container:
        assert len(container.streams.audio) == 1
        heard = np.concatenate([f.to_ndarray() for f in container.decode(audio=0)], axis=1)
    assert heard.shape[0] == 2 and np.abs(heard).max() > 0.1
    assert not os.path.exists(result + ".wav")


def test_a_clip_that_changes_its_rate_keeps_the_time_of_each_frame(pack, tmp_path):
    source = str(tmp_path / "vfr.mp4")
    ffmpeg("-f", "lavfi", "-i", "testsrc=s=320x180:r=30:d=4", "-vf", "select='lt(t,2)+not(mod(n,3))'",
           "-fps_mode", "vfr", "-c:v", "libx264", "-pix_fmt", "yuv420p", source)
    result = str(tmp_path / "out.mp4")
    pack.sound.join(FFMPEG, source, tone(4), result)
    assert packets(result) == packets(source)
    times = [at for at, _ in packets(source)]
    assert len({round(b - a, 2) for a, b in zip(sorted(times), sorted(times)[1:])}) > 1


def test_a_picture_an_mp4_cannot_hold_is_encoded_from_the_file(pack, tmp_path):
    source = clip(tmp_path / "in.mov", extra=["-c:v", "prores_ks"])
    result = str(tmp_path / "out.mp4")
    pack.sound.join(FFMPEG, source, tone(2), result)
    with av.open(result) as container:
        assert container.streams.video[0].codec.canonical_name == "h264"
        assert sum(1 for _ in container.decode(video=0)) == 60


def test_the_save_delivers_the_finished_file(pack, tmp_path):
    source = clip(tmp_path / "in.mp4")
    finished = str(tmp_path / "finished.mp4")
    pack.sound.join(FFMPEG, source, tone(2), finished)
    made = types.SimpleNamespace(anymatix_finished_file=finished)
    saved = pack.save.AnymatixSaveAnimatedMP4().save_video(made, "results", "one", "high_quality")
    assert saved["ui"]["images"] == [{"filename": "one.mp4", "subfolder": "results", "type": "output"}]
    assert os.listdir(tmp_path / "output" / "results") == ["one.mp4"]
    assert packets(str(tmp_path / "output" / "results" / "one.mp4")) == packets(source)
    assert os.path.exists(finished)


def test_the_joined_file_lives_as_long_as_a_video_that_reads_it(pack, tmp_path, monkeypatch):
    class VideoFromFile:
        def __init__(self, path):
            self.path = path

        def as_trimmed(self, *_args, **_kwargs):
            return VideoFromFile(self.path)

    latest = types.ModuleType("comfy_api.latest")
    latest.InputImpl = types.SimpleNamespace(VideoFromFile=VideoFromFile)
    monkeypatch.setitem(sys.modules, "comfy_api", types.ModuleType("comfy_api"))
    monkeypatch.setitem(sys.modules, "comfy_api.latest", latest)

    source = clip(tmp_path / "in.mp4")
    (made,) = pack.sound.AnymatixVideoWithSound().join(video(source), tone(2))
    path = made.anymatix_finished_file
    cut = made.as_trimmed(0.0, 1.0)
    del made
    gc.collect()
    assert os.path.exists(path)
    del cut
    gc.collect()
    assert not os.path.exists(path) and os.path.exists(source)


def test_a_cut_video_is_read_from_a_file_made_for_the_moment(pack, tmp_path):
    source = clip(tmp_path / "in.mp4")
    cut = types.SimpleNamespace(
        get_active_trim_window=lambda: (0.0, 1.0),
        save_to=lambda path: ffmpeg("-i", source, "-t", "1", "-c", "copy", path),
    )
    *_, seconds = pack.sound.AnymatixWatchVideo().watch(cut, 24.0, 8, 1, 9, 0.02, 32)
    assert seconds == pytest.approx(1, abs=0.1)
    assert os.listdir(tmp_path / "temp") == []
