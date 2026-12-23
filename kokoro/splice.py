"""Place sounds and silences between words of already generated speech."""
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

SAMPLE_RATE = 24000
SAMPLES_PER_FRAME = 600  # one unit of predicted duration

SENTENCE_END = frozenset('.!?…')
CLAUSE_END = frozenset(',;:—')
PAUSE_PHONEMES = SENTENCE_END | CLAUSE_END | frozenset(' ”“)(')


@dataclass
class Insert:
    sample: int
    audio: np.ndarray


def phoneme_edges(pred_dur: np.ndarray) -> np.ndarray:
    """Start sample of every phoneme, plus the end of the last one.

    `pred_dur` includes the boundary tokens Kokoro adds at each end.
    """
    return np.cumsum(pred_dur)[:-1] * SAMPLES_PER_FRAME


def cut_point(audio: np.ndarray, phonemes: str, edges: np.ndarray, index: int, position: float = 0.5) -> int:
    """Quietest sample in the gap that surrounds phoneme `index`. If silence
    fills part of the gap, `position` picks a point from its start (0) to its end (1).

    Predicted boundaries are approximate, so cutting exactly on one can clip a
    word. Searching the surrounding punctuation and spaces avoids that.
    """
    first = last = index
    while first > 0 and phonemes[first - 1] in PAUSE_PHONEMES:
        first -= 1
    while last < len(phonemes) and phonemes[last] in PAUSE_PHONEMES:
        last += 1
    start = 0 if first == 0 else int(edges[first])
    stop = len(audio) if last == len(phonemes) else int(edges[last])
    window = SAMPLE_RATE // 50
    if stop - start <= window:
        return min((start + stop) // 2, len(audio))
    power = np.convolve(audio[start:stop] ** 2, np.ones(window) / window, mode='valid')
    # Near-silent stretches tie on tiny numerical noise.
    quiet = np.flatnonzero(power <= max(power.min() * 2, 1e-7))
    return start + int(quiet[int((len(quiet) - 1) * position)]) + window // 2


def insert_audio(audio: np.ndarray, inserts: List[Insert], fade_ms: float = 8) -> np.ndarray:
    """Open `audio` at each insert point, fading both sides to avoid clicks."""
    fade = int(SAMPLE_RATE * fade_ms / 1000)
    pieces, previous = [], 0
    for insert in sorted(inserts, key=lambda i: i.sample):
        pieces += [audio[previous:insert.sample], insert.audio]
        previous = insert.sample
    pieces.append(audio[previous:])
    for i in range(0, len(pieces), 2):
        piece = pieces[i] = pieces[i].astype(np.float32, copy=True)
        n = min(fade, len(piece) // 2)
        ramp = np.linspace(0, 1, n, dtype=np.float32)
        if i > 0:
            piece[:n] *= ramp
        if i < len(pieces) - 1 and n:
            piece[-n:] *= ramp[::-1]
    return np.concatenate([p.astype(np.float32) for p in pieces])


def silence(seconds: float) -> np.ndarray:
    return np.zeros(max(0, int(seconds * SAMPLE_RATE)), dtype=np.float32)


def chunk_spans(phonemes: str, limit: int) -> List[Tuple[int, int]]:
    """Split into (start, stop) spans of at most `limit` phonemes, breaking
    after a sentence if possible, else a clause, else a word."""
    spans, start = [], 0
    while len(phonemes) - start > limit:
        window = phonemes[start:start + limit]
        for breaks in (SENTENCE_END, CLAUSE_END, ' '):
            at = max((i for i, p in enumerate(window) if p in breaks), default=-1)
            if at > 0:
                break
        else:
            at = limit - 1
        spans.append((start, start + at + 1))
        start += at + 1
    if start < len(phonemes):
        spans.append((start, len(phonemes)))
    return spans


def _window_rms(audio: np.ndarray, window: int = SAMPLE_RATE // 50) -> np.ndarray:
    count = max(1, len(audio) // window)
    return np.array([np.sqrt((w ** 2).mean()) for w in np.array_split(audio, count)])


def speech_level(audio: np.ndarray) -> float:
    """RMS of the sounding parts, ignoring silence around and between words."""
    rms = _window_rms(audio)
    return float(np.sqrt((rms[rms > rms.max() * 0.1] ** 2).mean()))


def trim(audio: np.ndarray, threshold: float = 0.02) -> np.ndarray:
    """Remove silence at both ends."""
    rms = _window_rms(audio)
    sounding = np.flatnonzero(rms > rms.max() * threshold)
    size = len(audio) / len(rms)
    return audio[int(sounding[0] * size):int((sounding[-1] + 1) * size)]
