"""Exercise expressive speech on the real model: write samples and measure them.

    python examples/expressive_check.py OUTPUT_FOLDER

Each sample is transcribed with a speech recogniser, so an edit that makes the
words harder to understand shows up as a higher word error rate (WER).
"""
import re
import sys
import traceback
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly, welch
from transformers import pipeline as hf_pipeline

from kokoro import ExpressivePipeline, KPipeline, Prosody
from kokoro.expressive import MOODS

RATE = 24000
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
recogniser = hf_pipeline('automatic-speech-recognition', 'openai/whisper-base.en')
SENTENCE = 'I never thought I would see you again, after all these years. The house looks just the same as before.'


def words(text):
    return re.sub(r"[^a-z' ]", ' ', text.lower().replace('-', ' ')).split()


def word_error_rate(expected, heard):
    a, b = words(expected), words(heard)
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1] / max(1, len(a))


def pitch_track(audio):
    hz = []
    for i in range(0, len(audio) - 1200, 480):
        w = audio[i:i + 1200]
        if np.sqrt((w ** 2).mean()) < 0.008:
            continue
        c = np.fft.irfft(np.abs(np.fft.rfft((w - w.mean()) * np.hanning(1200), 4096)) ** 2)[:600]
        k = np.argmax(c[60:400]) + 60
        hz.append(RATE / k if c[k] > 0.45 * c[0] else 0)
    return np.array(hz or [0.0])


def report(name, audio, expected=None):
    audio = np.asarray(audio)
    sf.write(out / f'{name}.wav', audio, RATE)
    hz = pitch_track(audio)
    voiced = hz[hz > 0]
    median = np.median(voiced) if len(voiced) else 0
    semitones = 12 * np.log2(voiced / median) if len(voiced) else np.zeros(1)
    f, power = welch(audio, RATE, nperseg=1024)
    heard, wer = '', ''
    if expected:
        heard = recogniser(resample_poly(audio, 2, 3).astype(np.float32))['text'].strip()
        wer = f'{word_error_rate(expected, heard):.2f}'
    level = 20 * np.log10(np.sqrt((audio ** 2).mean()) + 1e-9)
    print(f'| {name} | {len(audio) / RATE:.2f} | {level:.1f} | {np.abs(audio).max():.2f} | {median:.0f} '
          f'| {np.ptp(np.percentile(semitones, [10, 90])):.1f} | {len(voiced) / len(hz):.2f} '
          f'| {(f * power).sum() / power.sum():.0f} | {wer} | {heard if wer not in ("", "0.00") else ""} |', flush=True)


def heading(title):
    print(f'\n### {title}\n\n| sample | s | dB | peak | pitch Hz | pitch spread st | voiced | centroid Hz | WER | heard, if wrong |'
          '\n|---|---|---|---|---|---|---|---|---|---|', flush=True)


def spectrogram(name, audio):
    figure, axes = plt.subplots(2, 1, figsize=(14, 6), height_ratios=[1, 3], sharex=True)
    axes[0].plot(np.arange(len(audio)) / RATE, audio, linewidth=0.4)
    axes[1].specgram(audio + 1e-7 * np.random.default_rng(0).normal(size=len(audio)), NFFT=512, noverlap=384,
                     Fs=RATE, vmin=-140, vmax=-40)
    axes[1].set(xlabel='seconds', ylabel='Hz')
    figure.suptitle(name)
    figure.tight_layout()
    figure.savefig(out / f'{name}.png', dpi=80)
    plt.close(figure)


base = KPipeline('a', repo_id='hexgrad/Kokoro-82M')
speak = ExpressivePipeline(base)
failed = False


def section(function):
    """Report a failure but carry on, so one run shows every problem."""
    global failed
    heading(function.__doc__)
    try:
        function()
    except Exception:
        failed = True
        print('\n```\n' + traceback.format_exc() + '```\n', flush=True)


@section
def controls():
    """Raw controls, one at a time"""
    phonemes = speak._phonemize(SENTENCE)
    style = base.load_voice('af_heart')[len(phonemes) - 1]

    def render(**edits):
        torch.manual_seed(0)
        return base.model(phonemes, style, prosody=Prosody(**edits) if edits else None).numpy()
    plain = render()
    assert np.array_equal(plain, render()), 'rendering is not repeatable'
    print(f'<!-- neutral prosody differs from the original by at most {np.abs(plain - render(pitch=0.0)).max():.2g} -->')
    report('control_none', plain, SENTENCE)
    for name, edits in {
        'pitch_+2': dict(pitch=2.0), 'pitch_+4': dict(pitch=4.0), 'pitch_-2': dict(pitch=-2.0), 'pitch_-4': dict(pitch=-4.0),
        'range_0.5': dict(pitch_range=0.5), 'range_1.5': dict(pitch_range=1.5), 'range_2': dict(pitch_range=2.0),
        'energy_-2': dict(energy=-2.0), 'energy_-1': dict(energy=-1.0), 'energy_+1': dict(energy=1.0), 'energy_+2': dict(energy=2.0),
        'slow_1.3': dict(duration=1.3), 'fast_0.75': dict(duration=0.75), 'whisper': dict(voicing=0.0),
    }.items():
        report(f'control_{name}', render(**edits), SENTENCE)


@section
def moods():
    """Moods, two voices"""
    for voice in ('af_heart', 'am_michael'):
        for mood in MOODS:
            report(f'mood_{voice}_{mood}', speak.render(SENTENCE, voice, mood=mood, natural=False), SENTENCE)


@section
def sounds():
    """Non-verbal sounds"""
    for voice in ('af_heart', 'am_michael'):
        for kind in ('breath', 'exhale', 'gasp', 'sigh', 'laugh', 'hmm'):
            audio = speak.render(f'[{kind}]', voice)
            report(f'sound_{voice}_{kind}', audio)
            spectrogram(f'sound_{voice}_{kind}', audio)


@section
def laugh_variants():
    """Laugh variants"""
    from kokoro.expressive import VocalSound
    def pulses(h, vowel, count, end, h_len, v_len, start_pitch, fall):
        text, dur, pitch = '', [], []
        for i in range(count):
            for p in h + vowel:
                text += p; dur.append(h_len if p == 'h' else v_len); pitch.append(start_pitch - fall * i)
        return text + end, dur + [1], pitch + [pitch[-1]]
    for voice in ('af_heart', 'am_michael'):
        profile = speak._profile(voice)
        for name, args in {
            'a': ('h', 'ɑ', 3, '!', 0.9, 0.9, 2, 0), 'b': ('h', 'ɑ', 4, '.', 1.6, 0.6, 4, 1.5), 'c': ('h', 'ʌ', 4, '.', 1.6, 0.6, 4, 1.5),
            'd': ('h', 'ə', 5, '.', 1.8, 0.7, 5, 1.5), 'e': ('h', 'ˈʌ', 4, '!', 1.4, 0.6, 4, 1.5), 'f': ('h', 'ɛ', 4, '.', 1.6, 0.6, 4, 1.5),
        }.items():
            text, duration, pitch = pulses(*args)
            audio = speak._vocal(VocalSound(text, Prosody(duration=duration, pitch=pitch)), profile)
            report(f'laugh_{voice}_{name}', audio, 'ha ha ha ha')
            spectrogram(f'laugh_{voice}_{name}', audio)


@section
def scenes():
    """Scenes, original Kokoro against expressive"""
    for name, text in {
        'story': 'It was late when I finally got home. The lights were off, and the door was open. I stood there for a '
                 'moment, listening, trying to remember whether I had locked it that morning. Then I heard someone in the kitchen.',
        'tags': "[breath] I missed you. [pause:0.6] [whisper]Don't tell anyone I said that.[/whisper] [laugh] "
                "[happy]Anyway, how have you been?[/happy] [sigh] [sad]I have been so tired lately.[/sad]",
        'mid_sentence': 'I just wanted to say [breath] that I am really proud of you.',
    }.items():
        spoken = re.sub(r'\[/?[a-z]+(:[\d.]+)?\]', ' ', text)
        for voice in ('af_heart', 'am_michael'):
            plain = np.concatenate([r.audio.numpy() for r in base(spoken, voice=voice)])
            report(f'scene_{name}_{voice}_original', plain, spoken)
            audio = speak.render(text, voice)
            report(f'scene_{name}_{voice}_expressive', audio, spoken)
            spectrogram(f'scene_{name}_{voice}_expressive', audio)


sys.exit(failed)
