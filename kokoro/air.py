"""Breaths and whispers: noise shaped by the speaking voice.

Both are turbulent air filtered by the speaker's mouth and throat. The filter
is measured from the voice itself, so the result sounds like the same person.
"""
import numpy as np
from .splice import SAMPLE_RATE

FFT = 1024
WHISPER_FFT, WHISPER_HOP = 512, 128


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
    # The envelope comes from speech, where the vocal folds favour low
    # frequencies. Air alone does not, so undo that slope.
    colour *= np.clip(hz / 1000, 0.05, 3) ** 0.8 / np.sqrt(1 + (hz / 4500) ** 4)
    noise = np.fft.irfft(spectrum * colour, n)
    sound = noise * _amplitude(seconds, n, kind, rng)
    return (sound * rms / np.sqrt((sound ** 2).mean())).astype(np.float32)


def whisper(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Replace the voice in `audio` with noise, keeping how it is articulated.

    Removing the pitch inside Kokoro leaves some buzz, because the decoder
    partly restores it. Here each frame keeps only its spectral envelope.
    """
    n, hop = WHISPER_FFT, WHISPER_HOP
    window = np.sqrt(np.hanning(n + 1)[:-1])
    size = len(audio) + 2 * n
    padded = np.pad(audio, (n, 2 * n - len(audio) % hop))
    noise = rng.normal(size=len(padded))
    starts = np.arange(0, size, hop)

    def spectra(signal):
        return np.fft.rfft(np.stack([signal[s:s + n] for s in starts]) * window, axis=1)

    cepstrum = np.fft.irfft(np.log(np.abs(spectra(padded)) + 1e-7), axis=1)
    keep = 48  # below the pitch period of any speaking voice
    cepstrum[:, keep:n - keep + 1] = 0
    envelope = np.exp(np.fft.rfft(cepstrum, axis=1).real)
    # A whisper has little of the low-frequency energy of the vocal folds.
    hz = np.fft.rfftfreq(n, 1 / SAMPLE_RATE)
    envelope *= np.sqrt((hz ** 2 + 150 ** 2) / (hz ** 2 + 700 ** 2))
    frames = np.fft.irfft(spectra(noise) * envelope, axis=1) * window
    out = np.zeros(starts[-1] + n)
    for start, frame in zip(starts, frames):
        out[start:start + n] += frame
    out = out[n:n + len(audio)]
    return (out * np.sqrt((audio ** 2).mean() / ((out ** 2).mean() + 1e-12))).astype(np.float32)
