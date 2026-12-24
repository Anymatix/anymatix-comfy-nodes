"""
A NEW SOUND FOR A VIDEO, WITHOUT HOLDING THE VIDEO AS PICTURES.

ComfyUI's GetVideoComponents turns every frame into full-size floats: 35 s at
1920x1056 and 60 fps are 50 GB, and the system kills the engine. A model that
listens to a clip needs a few hundred small pictures of it, and the finished
file needs none: its picture is already compressed in the file it came from.

`AnymatixWatchVideo` reads the clip once and keeps only the frames to watch,
each made small as it is read. `AnymatixVideoWithSound` puts a new sound track
beside the file's own picture stream, copied as it is.
"""

import contextlib
import math
import os
import subprocess
import tempfile
import weakref

import numpy as np

from .anymatix_media_length import snap_frame_count

# What an MP4 can hold as it is. Any other picture stream is encoded once, read from the file.
COPIED_CODECS = ("h264", "hevc", "av1", "vp9", "mpeg4")


def watched_size(width, height, megapixels, size_multiple):
    """The size ImageScaleToTotalPixels gives: the nearest multiples to that many pixels."""
    scale = math.sqrt(megapixels * 1024 * 1024 / (width * height))
    return tuple(max(1, round(side * scale / size_multiple)) * size_multiple for side in (width, height))


def frames_at(frames, times):
    """
    For each time, in order, the frame shown nearest to it: `(place, frame)`.

    `frames` yields `(seconds, frame)` and is read once, two frames at a time. By time and not by
    number: a phone changes its rate while it films, and there the two are not the same moment.
    """
    place = 0
    before = None
    for seconds, frame in frames:
        while before is not None and place < len(times) and times[place] < (before[0] + seconds) / 2:
            yield place, before[1]
            place += 1
        if place == len(times):
            return
        before = (seconds, frame)
    while before is not None and place < len(times):
        yield place, before[1]
        place += 1


@contextlib.contextmanager
def _file_of(video):
    """The video as a file that can be read: its own when it is whole, one made for the moment when it was cut."""
    whole = video.get_active_trim_window() == (0.0, 0.0) and getattr(video, "get_active_crop_rect", lambda: None)() is None
    source = video.get_stream_source() if whole else None
    if isinstance(source, str):
        yield source
        return
    path = _temporary(".mp4")
    try:
        if source is None:
            video.save_to(path)
        else:
            with open(path, "wb") as f:
                f.write(source.getbuffer())
        yield path
    finally:
        os.remove(path)


def _temporary(extension):
    """In ComfyUI's temp folder, which ComfyUI empties when it starts."""
    import folder_paths

    folder = folder_paths.get_temp_directory()
    os.makedirs(folder, exist_ok=True)
    handle, path = tempfile.mkstemp(prefix="anymatix-video-", suffix=extension, dir=folder)
    os.close(handle)
    return path


def _seconds(container, stream):
    """How long the picture lasts, from the file's header."""
    if stream.duration:
        return float(stream.duration * stream.time_base)
    if container.duration:
        return container.duration / 1_000_000
    raise ValueError("This video does not say how long it is.")


def _timed_frames(container, stream):
    first = None
    for number, frame in enumerate(container.decode(stream)):
        seconds = number / float(stream.average_rate or 1) if frame.pts is None else float(frame.pts * stream.time_base)
        first = seconds if first is None else first
        yield seconds - first, frame


def watch(path, frame_rate, multiple_of, offset, minimum, megapixels, size_multiple):
    """`(pictures, seconds)`: a float32 array [count, height, width, 3], and how long the clip is."""
    import av

    with av.open(path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        seconds = _seconds(container, stream)
        in_file = stream.frames or round(seconds * float(stream.average_rate or frame_rate))
        count = snap_frame_count(seconds, frame_rate, multiple_of, offset, minimum, max(minimum, in_file))
        pictures = None
        made = None
        for place, frame in frames_at(_timed_frames(container, stream), [i * seconds / count for i in range(count)]):
            if made is None or made[0] is not frame:
                quarter_turns = int(round(frame.rotation / 90)) % 4
                turned = quarter_turns % 2 == 1
                seen = (frame.height, frame.width) if turned else (frame.width, frame.height)
                width, height = watched_size(*seen, megapixels, size_multiple)
                stored = (height, width) if turned else (width, height)
                small = frame.reformat(*stored, format="rgb24", interpolation="LANCZOS").to_ndarray()
                made = (frame, np.rot90(small, k=quarter_turns))
            if pictures is None:
                pictures = np.empty((count, *made[1].shape), dtype=np.float32)
            np.divide(made[1], 255.0, out=pictures[place], dtype=np.float32)
    if pictures is None:
        raise ValueError("This video has no picture that can be read.")
    return pictures, seconds


def _write_wav(path, audio):
    import wave

    waveform = audio["waveform"]
    waveform = (waveform[0] if waveform.dim() == 3 else waveform).detach().float().cpu().numpy()
    samples = (np.clip(waveform.T, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(path, "wb") as out:
        out.setnchannels(samples.shape[1])
        out.setsampwidth(2)
        out.setframerate(int(audio["sample_rate"]))
        out.writeframes(samples.tobytes())


def join_command(ffmpeg, source, sound, result, codec, picture_delay, labels):
    """
    The picture of `source` and the sound of `sound`, in one MP4.

    The picture stream is copied, so its pixels, its rotation and the time of each frame stay what
    they were. What else the file says of itself (a phone writes where it was) is left out.
    """
    if codec in COPIED_CODECS:
        # Apple players open HEVC in an MP4 only under this name.
        picture = ["-c:v", "copy", *(["-tag:v", "hvc1"] if codec == "hevc" else [])]
    else:
        picture = ["-c:v", "libx264", "-crf", "15", "-pix_fmt", "yuv420p", "-fps_mode", "passthrough"]
    return [
        ffmpeg, "-y", "-loglevel", "error",
        "-i", source,
        "-itsoffset", f"{picture_delay:.6f}", "-i", sound,
        "-map", "0:v:0", "-map", "1:a:0", "-map_metadata", "-1", "-map_chapters", "-1",
        *picture, "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart", *labels, result,
    ]


def join(ffmpeg, source, audio, result, labels=()):
    import av

    with av.open(source) as container:
        stream = container.streams.video[0]
        codec = stream.codec.canonical_name
        # ffmpeg starts the file at its earliest stream; the sound starts with the picture.
        started = (container.start_time or 0) / 1_000_000
        delay = max(0.0, float((stream.start_time or 0) * stream.time_base) - started)
    sound = result + ".wav"
    try:
        _write_wav(sound, audio)
        done = subprocess.run(
            join_command(ffmpeg, source, sound, result, codec, delay, labels), capture_output=True, text=True
        )
    finally:
        if os.path.exists(sound):
            os.remove(sound)
    if done.returncode != 0:
        raise RuntimeError(f"The new sound could not be joined to the video: {done.stderr.strip()[-800:]}")


class AnymatixWatchVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VIDEO",),
                "frame_rate": ("FLOAT", {"default": 24.0, "min": 0.01, "max": 1000.0, "step": 0.01, "tooltip": "Pictures a second, never more than the clip has."}),
                "multiple_of": ("INT", {"default": 8, "min": 1, "max": 1024, "tooltip": "The count is multiple_of * n + offset. LTX wants 8n+1."}),
                "offset": ("INT", {"default": 1, "min": 0, "max": 1024}),
                "minimum": ("INT", {"default": 9, "min": 1, "max": 100000}),
                "megapixels": ("FLOAT", {"default": 0.36, "min": 0.01, "max": 16.0, "step": 0.01, "tooltip": "The size each picture is kept at."}),
                "size_multiple": ("INT", {"default": 32, "min": 1, "max": 256}),
            }
        }

    RETURN_TYPES = ("IMAGE", "INT", "FLOAT", "FLOAT")
    RETURN_NAMES = ("images", "frames", "frame_rate", "duration")
    FUNCTION = "watch"
    CATEGORY = "Anymatix"
    DESCRIPTION = "The pictures a model watches of a clip: spread evenly over all of it, made small as they are read, so a long or large clip does not fill the memory. Also how many they are, how many a second, and how long the clip is."

    def watch(self, video, frame_rate, multiple_of, offset, minimum, megapixels, size_multiple):
        import torch

        with _file_of(video) as source:
            pictures, seconds = watch(source, frame_rate, multiple_of, offset, minimum, megapixels, size_multiple)
        return (torch.from_numpy(pictures), len(pictures), len(pictures) / seconds, seconds)


def finished_video(path):
    """
    A VIDEO whose file is already what should be delivered: `AnymatixSaveAnimatedMP4` copies it.

    The file goes when nothing can read it any more, so a person's clips do not pile up on the machine:
    a video cut from this one reads the same file, and holds it.
    """
    from comfy_api.latest import InputImpl

    class FinishedVideo(InputImpl.VideoFromFile):
        def _cut(self, cut):
            if cut is not None and cut is not self:
                cut.anymatix_cut_from = self
            return cut

        def as_trimmed(self, *args, **kwargs):
            return self._cut(super().as_trimmed(*args, **kwargs))

        def as_cropped(self, *args, **kwargs):
            return self._cut(super().as_cropped(*args, **kwargs))

    video = FinishedVideo(path)
    video.anymatix_finished_file = path
    weakref.finalize(video, _remove, path)
    return video


def _remove(path):
    with contextlib.suppress(FileNotFoundError):
        os.remove(path)


class AnymatixVideoWithSound:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VIDEO",),
                "audio": ("AUDIO", {"tooltip": "The new sound. It replaces the one the video has."}),
            }
        }

    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    FUNCTION = "join"
    CATEGORY = "Anymatix"
    DESCRIPTION = "The same video with a new sound. The picture is copied from the file, not made again."

    def join(self, video, audio):
        from .anymatix_ai_disclosure import ffmpeg_metadata_args
        from .anymatix_save_animated_mp4 import FFMPEG_EXE

        result = _temporary(".mp4")
        with _file_of(video) as source:
            join(FFMPEG_EXE, source, audio, result, ffmpeg_metadata_args())
        return (finished_video(result),)
