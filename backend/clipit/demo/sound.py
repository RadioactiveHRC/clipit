"""The demo game's sound: a murmuring crowd that cheers, and the referee's whistle.

ClipIt listens for moments when the crowd is suddenly much louder than usual (audio.py), so the
demo needs a crowd. It is made from random noise, because that is what a far-away crowd sounds like.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from .story import Story

RATE = 48000
MURMUR = 0.02  # the crowd's usual loudness (1.0 = the loudest a sound file can hold)
CHEER = 0.22  # a full cheer: about 11x the murmur (+21 dB)
WHISTLE = 0.10


def _swell(times: np.ndarray, start: float, rise: float, hold: float, fall: float) -> np.ndarray:
    """0 before `start`, up to 1, stay there for `hold` seconds, then slowly back to 0."""
    return np.clip((times - start) / rise, 0, 1) * np.clip((start + rise + hold + fall - times) / fall, 0, 1)


def crowd_and_whistle(story: Story) -> np.ndarray:
    times = np.arange(round(story.seconds * RATE)) / RATE
    noise = np.random.default_rng(7).normal(0, 1, len(times))  # the same "random" noise every time
    noise = np.convolve(noise, np.ones(12) / 12, mode="same")  # take the hiss out: crowds rumble
    noise /= noise.std()
    loudness = MURMUR * (1 + 0.2 * np.sin(2 * np.pi * times / 9))
    for second, how_loud in story.cheers:
        loudness += CHEER * how_loud * _swell(times, second, rise=0.4, hold=1.2, fall=1.5)
    sound = noise * loudness
    for second in story.whistles:
        trill = np.sin(2 * np.pi * 2900 * times + 6 * np.sin(2 * np.pi * 35 * times))
        sound += WHISTLE * trill * _swell(times, second, rise=0.02, hold=0.35, fall=0.05)
    return np.clip(sound, -1, 1)


def save_sound(story: Story, path: Path) -> None:
    samples = (crowd_and_whistle(story) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes(samples.tobytes())
