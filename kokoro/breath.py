"""Breath sounds, coloured to match the speaking voice.

A breath is turbulent noise filtered by the speaker's mouth and throat. The
filter is measured from the voice's own whispered vowel, so a breath sounds
like it comes from the same person as the words around it.
"""
import numpy as np
from .splice import SAMPLE_RATE

FFT = 1024


def spectral_envelope(audio: np.ndarray) -> np.ndarray:
    """Smoothed average magnitude spectrum of the louder parts of `audio`."""
    frames = np.lib.stride_tricks.sliding_window_view(audio, FFT)[::FFT // 4]
    power = (frames ** 2).mean(axis=1)
    loud = frames[power >= np.quantile(power, 0.5)]
    spectrum = np.sqrt((np.abs(np.fft.rfft(loud * np.hanning(FFT), axis=1)) ** 2).mean(axis=0))
    kernel = np.hanning(9)
    smooth = np.convolve(np.pad(spectrum, 4, mode='edge'), kernel / kernel.sum(), mode='valid')
    return smooth / smooth.max()


def _amplitude(seconds: float, n: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0, 1, n)
    if kind == 'exhale':  # quick onset, long decay
        shape = np.minimum(t / 0.15, 1) * (1 - t) ** 1.3
    else:                 # an inhale swells, then stops as the speaker starts to talk
        shape = np.sin(np.pi / 2 * np.minimum(t / 0.65, 1)) ** 1.5 * np.minimum((1 - t) / 0.2, 1)
    # Airflow is never perfectly steady.
    knots = max(4, int(seconds * 14))
    flutter = np.interp(t, np.linspace(0, 1, knots), rng.normal(1, 0.12, knots))
    return shape * flutter


def breath(envelope: np.ndarray, seconds: float, rms: float, rng: np.random.Generator,
           kind: str = 'inhale') -> np.ndarray:
    n = int(seconds * SAMPLE_RATE)
    spectrum = np.fft.rfft(rng.normal(size=n))
    hz = np.fft.rfftfreq(n, 1 / SAMPLE_RATE)
    # Resonances sit slightly higher when air is drawn in than when it is let out.
    shift = 1.0 if kind == 'exhale' else 1.12
    colour = np.interp(hz / shift, np.fft.rfftfreq(FFT, 1 / SAMPLE_RATE), envelope)
    colour *= 1 / np.sqrt(1 + (250 / np.maximum(hz, 1)) ** 4)  # no rumble
    noise = np.fft.irfft(spectrum * colour, n)
    sound = noise * _amplitude(seconds, n, kind, rng)
    return (sound * rms / np.sqrt((sound ** 2).mean())).astype(np.float32)
