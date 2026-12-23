"""
The parts of the Qwen3-TTS nodes that are plain Python: the languages the card
offers, and how long a text may take to say.

Kept apart from anymatix_qwen_tts.py so the tests read them without torch or
ComfyUI on the path.
"""

from __future__ import annotations

from typing import Optional

AUTO_LANGUAGE = "Detect automatically"
#: The ten languages in the checkpoints' own `codec_language_id` table.
LANGUAGES = (
    "Chinese", "English", "French", "German", "Italian",
    "Japanese", "Korean", "Portuguese", "Russian", "Spanish",
)
LANGUAGE_OPTIONS = [AUTO_LANGUAGE, *LANGUAGES]

FRAMES_PER_SECOND = 12.5


def language_name(option: str) -> Optional[str]:
    """The checkpoint's name of a dropdown option; None lets the model decide."""
    if option == AUTO_LANGUAGE:
        return None
    if option not in LANGUAGES:
        raise ValueError(f"Qwen3-TTS does not speak {option!r}. It speaks {', '.join(LANGUAGES)}.")
    return option.lower()


def _is_syllable(character: str) -> bool:
    """Chinese, Japanese and Korean write a syllable or more in one character."""
    return any(low <= ord(character) <= high for low, high in ((0x3040, 0x30FF), (0x3400, 0x9FFF), (0xAC00, 0xD7AF)))


def expected_frames(text: str) -> int:
    """About how many codec frames the text takes: 14 letters, or 4.5 syllables, a second."""
    syllables = sum(map(_is_syllable, text))
    seconds = (len(text) - syllables) / 14 + syllables / 4.5
    return max(2, round(seconds * FRAMES_PER_SECOND))


def longest_frames(text: str) -> int:
    """
    Past this many frames the model has lost the end of the text and would go
    on for minutes: ten seconds, and six times what the text should take (a
    slow voice, long pauses, numbers written in digits).
    """
    return round(10 * FRAMES_PER_SECOND) + 6 * expected_frames(text)
