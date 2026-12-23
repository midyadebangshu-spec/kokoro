"""Expressive speech from the unmodified Kokoro weights.

    from kokoro import ExpressivePipeline
    speak = ExpressivePipeline('a')
    audio = speak.render("[breath] I missed you. [whisper]Don't tell anyone.[/whisper]", voice='af_heart')
"""
from dataclasses import dataclass, field
from typing import Dict, Generator, List, Optional, Tuple, Union
import re
import numpy as np
import torch

from .air import breath, spectral_envelope, whisper
from .markup import Event, Speech, parse
from .model import KModel
from .pipeline import KPipeline
from .prosody import Prosody
from .splice import (CLAUSE_END, SAMPLE_RATE, SENTENCE_END, Insert, chunk_spans, cut_point,
                     insert_audio, phoneme_edges, silence, speech_level, trim)

MAX_PHONEMES = 400  # Kokoro accepts 510 but starts to rush near the limit
PARAGRAPH_PAUSE = 0.5
# Open vowels and /h/, the sounds closest to breathing.
CALIBRATION = 'hˌɑ hˌʌ hˌə hˌɑ hˌʌ.'


@dataclass(frozen=True)
class Mood:
    """How a stretch of speech is delivered.

    speed:       above 1 is faster
    pitch:       shift in semitones
    pitch_range: above 1 is more animated, below 1 is flatter
    volume:      change in dB
    pause:       multiplier on the pauses at punctuation
    whisper:     speak without voice
    """
    speed: float = 1.0
    pitch: float = 0.0
    pitch_range: float = 1.0
    volume: float = 0.0
    pause: float = 1.0
    whisper: bool = False


MOODS: Dict[str, Mood] = {
    'neutral': Mood(),
    'happy': Mood(speed=1.06, pitch=1.2, pitch_range=1.3, volume=1),
    'excited': Mood(speed=1.14, pitch=2.0, pitch_range=1.5, volume=2.5, pause=0.8),
    'sad': Mood(speed=0.86, pitch=-1.2, pitch_range=0.6, volume=-3, pause=1.4),
    'angry': Mood(speed=1.08, pitch=-0.5, pitch_range=1.4, volume=4, pause=0.7),
    'calm': Mood(speed=0.92, pitch=-0.5, pitch_range=0.8, volume=-1.5, pause=1.3),
    'serious': Mood(speed=0.94, pitch=-1.0, pitch_range=0.75, pause=1.2),
    'whisper': Mood(speed=0.92, volume=-5, pause=1.2, whisper=True),
}


@dataclass
class Line:
    """Phonemes with one mood name each, and events placed before an index."""
    phonemes: str = ''
    moods: List[str] = field(default_factory=list)
    events: List[Tuple[int, Event]] = field(default_factory=list)

    def add(self, phonemes: str, mood: str):
        if self.phonemes and not self.phonemes.endswith(' '):
            phonemes = ' ' + phonemes
        self.phonemes += phonemes
        self.moods += [mood] * len(phonemes)

    def add_event(self, event: Event):
        # Without punctuation the words run together and leave no gap to use.
        spoken = self.phonemes.rstrip()
        if spoken and spoken[-1] not in SENTENCE_END | CLAUSE_END:
            self.phonemes, self.moods = spoken + ',', self.moods[:len(spoken)] + [self.moods[len(spoken) - 1]]
        self.events.append((len(self.phonemes), event))


@dataclass(frozen=True)
class VocalSound:
    """A non-verbal sound spoken by the model itself, in the current voice."""
    phonemes: str
    prosody: Prosody
    gain: float = 1.0


VOCAL_SOUNDS = {
    # Airy pulses, about five a second, that fall in pitch and die away.
    'laugh': VocalSound('həhəhəhəhə.', Prosody(
        duration=[1.8, 0.7] * 5 + [1.0],
        pitch=[5.0, 5.0, 3.5, 3.5, 2.0, 2.0, 0.5, 0.5, -1.0, -1.0, -1.0]), 0.8),
    'hmm': VocalSound('hˈəm.', Prosody(duration=1.4, pitch=-1.0), 0.7),
}
# kind: (seconds, level relative to the speech around it)
BREATHS = {'breath': (0.42, 0.1), 'exhale': (0.6, 0.09), 'gasp': (0.26, 0.22)}
LEADS_INTO_SPEECH = ('breath', 'gasp')


@dataclass
class VoiceProfile:
    """Measurements of one voice that non-verbal sounds are matched to."""
    pack: torch.Tensor
    level: float            # typical loudness (RMS) while speaking
    envelope: np.ndarray    # spectrum of the voice's whispered vowels


class ExpressivePipeline:
    """Adds breaths, pauses, moods and non-verbal sounds to a KPipeline.

    With `natural=True`, breaths and slightly uneven pauses are also placed
    automatically where a speaker would run out of air.

    Results carry the model's `pred_dur`, which does not count inserted sounds.
    """

    def __init__(self, pipeline: Union[KPipeline, str] = 'a', moods: Optional[Dict[str, Mood]] = None):
        if isinstance(pipeline, str):
            pipeline = KPipeline(pipeline, repo_id='hexgrad/Kokoro-82M')
        self.pipeline = pipeline
        self.moods = {**MOODS, **(moods or {})}
        self._profiles: Dict[str, VoiceProfile] = {}

    def render(self, text: str, voice: str, **options) -> np.ndarray:
        """Like calling the pipeline, but returns all the audio in one array."""
        parts = [result.audio.numpy() for result in self(text, voice, **options)]
        return np.concatenate(parts) if parts else silence(0)

    def __call__(
        self,
        text: str,
        voice: str,
        speed: float = 1.0,
        mood: str = 'neutral',
        natural: bool = True,
        seed: int = 0,
    ) -> Generator[KPipeline.Result, None, None]:
        if mood not in self.moods:
            raise ValueError(f'Unknown mood {mood!r}. Choose from {", ".join(self.moods)}')
        rng = np.random.default_rng(seed)
        profile = self._profile(voice)
        line = self._read(parse(text, self.moods, mood))
        spans = chunk_spans(line.phonemes, MAX_PHONEMES) or [(0, 0)]
        for start, stop in spans:
            events = [(max(0, at - start), event) for at, event in line.events
                      if start < at <= stop or (at == 0 and start == 0)]
            phonemes, moods = line.phonemes[start:stop], line.moods[start:stop]
            lead = len(phonemes) - len(phonemes.lstrip())
            phonemes, moods = phonemes[lead:], moods[lead:]
            events = [(max(0, at - lead), event) for at, event in events]
            audio, pred_dur = self._speak(phonemes, moods, events, profile, speed, natural, rng)
            yield KPipeline.Result(
                graphemes='', phonemes=phonemes,
                output=KModel.Output(audio=torch.from_numpy(audio), pred_dur=pred_dur))

    def _read(self, items: List[Union[Speech, Event]]) -> Line:
        line = Line()
        for item in items:
            if isinstance(item, Event):
                line.add_event(item)
                continue
            for i, paragraph in enumerate(re.split(r'\n+', item.text)):
                if i and line.phonemes:
                    line.add_event(Event('pause', PARAGRAPH_PAUSE))
                phonemes = self._phonemize(paragraph)
                if phonemes:
                    line.add(phonemes, item.mood)
        return line

    def _phonemize(self, text: str) -> str:
        if not text.strip():
            return ''
        phonemes, tokens = self.pipeline.g2p(text)
        if self.pipeline.lang_code in 'ab':
            for token in tokens:
                token.phonemes = token.phonemes or ''
            phonemes = KPipeline.tokens_to_ps(tokens)
        # Only phonemes the model knows get a duration, so drop the rest here
        # to keep phoneme positions and predicted durations in step.
        return ''.join(p for p in phonemes or '' if p in self.pipeline.model.vocab).strip()

    def _speak(self, phonemes, moods, events, profile, speed, natural, rng):
        if not phonemes:
            return np.concatenate([self._sound(e, profile, rng) for _, e in events] or [silence(0)]), None
        output = self.pipeline.model(
            phonemes, profile.pack[len(phonemes) - 1], speed, return_output=True,
            prosody=self._prosody(phonemes, [self.moods[m] for m in moods]))
        edges = phoneme_edges(output.pred_dur.numpy())
        audio = self._deliver(output.audio.numpy(), edges, [self.moods[m] for m in moods], rng)
        inserts = [Insert(cut_point(audio, phonemes, edges, at, 0.8 if event.kind in LEADS_INTO_SPEECH else 0.5),
                          self._sound(event, profile, rng))
                   for at, event in events]
        if natural:
            taken = {at for at, _ in events}
            inserts += self._natural_inserts(audio, phonemes, edges, taken, profile, rng)
        return insert_audio(audio, inserts), output.pred_dur

    @staticmethod
    def _prosody(phonemes: str, moods: List[Mood]) -> Prosody:
        punctuation = SENTENCE_END | CLAUSE_END
        return Prosody(
            duration=[(m.pause if p in punctuation else 1) / m.speed for p, m in zip(phonemes, moods)],
            pitch=[m.pitch for m in moods],
            pitch_range=[m.pitch_range for m in moods],
            voicing=[0.0 if m.whisper else 1.0 for m in moods])

    @staticmethod
    def _deliver(audio: np.ndarray, edges: np.ndarray, moods: List[Mood], rng) -> np.ndarray:
        """Apply the parts of a mood that act on sound rather than on prosody."""
        def curve(values: List[float]) -> np.ndarray:
            # One value per phoneme, gliding over 20 ms at each change.
            middles = (edges[:-1] + edges[1:]) / 2
            knots, heights = [middles[0]], [values[0]]
            for i in range(1, len(values)):
                if values[i] != values[i - 1]:
                    knots += [edges[i] - SAMPLE_RATE // 100, edges[i] + SAMPLE_RATE // 100]
                    heights += [values[i - 1], values[i]]
            return np.interp(np.arange(len(audio)), knots, heights)

        if any(m.whisper for m in moods):
            whispered = curve([float(m.whisper) for m in moods])
            audio = audio * (1 - whispered) + whisper(audio, rng) * whispered
        if any(m.volume for m in moods):
            audio = audio * 10 ** (curve([m.volume for m in moods]) / 20)
            peak = np.abs(audio).max()
            audio = audio * min(1, 0.98 / peak) if peak else audio
        return audio.astype(np.float32)

    def _natural_inserts(self, audio, phonemes, edges, taken, profile, rng) -> List[Insert]:
        """Breathe at sentence ends, or at a clause if the sentence is long."""
        inserts, last_breath = [], 0.0
        for i, phoneme in enumerate(phonemes[:-1]):
            at = i + 1
            if phoneme not in SENTENCE_END | CLAUSE_END or phonemes[at] in SENTENCE_END | CLAUSE_END:
                continue
            now = edges[at] / SAMPLE_RATE
            if any(abs(at - t) <= 1 for t in taken):
                last_breath = now
                continue
            ends_sentence = phoneme in SENTENCE_END
            if now - last_breath > (rng.uniform(2.5, 4.0) if ends_sentence else rng.uniform(5.0, 7.0)):
                seconds = rng.uniform(0.32, 0.5) if ends_sentence else rng.uniform(0.2, 0.3)
                sound = np.concatenate([silence(rng.uniform(0.05, 0.15)),
                                        self._breath('breath', profile, rng, seconds) * rng.uniform(0.6, 1),
                                        silence(rng.uniform(0.0, 0.03))])
                position, last_breath = 0.8, now
            elif ends_sentence:
                sound, position = silence(rng.uniform(0.05, 0.25)), 0.5
            else:
                continue
            inserts.append(Insert(cut_point(audio, phonemes, edges, at, position), sound))
        return inserts

    def _sound(self, event: Event, profile: VoiceProfile, rng) -> np.ndarray:
        if event.kind == 'pause':
            return silence(event.seconds if event.seconds is not None else 0.5)
        if event.kind in BREATHS:
            sound = self._breath(event.kind, profile, rng, event.seconds)
        elif event.kind == 'sigh':
            seconds = event.seconds or 1.4
            sound = np.concatenate([self._breath('breath', profile, rng, seconds * 0.35), silence(0.05),
                                    self._breath('exhale', profile, rng, seconds * 0.65) * 2])
        else:
            sound = self._vocal(VOCAL_SOUNDS[event.kind], profile)
        return np.concatenate([silence(0.08), sound, silence(0.02 if event.kind in LEADS_INTO_SPEECH else 0.08)])

    def _breath(self, kind: str, profile: VoiceProfile, rng, seconds: Optional[float] = None) -> np.ndarray:
        default_seconds, loudness = BREATHS[kind]
        return breath(profile.envelope, seconds or default_seconds, profile.level * loudness, rng,
                      'exhale' if kind == 'exhale' else 'inhale')

    def _vocal(self, sound: VocalSound, profile: VoiceProfile) -> np.ndarray:
        audio = self._generate(sound.phonemes, profile.pack, sound.prosody)
        audio = trim(audio)
        return audio * (sound.gain * profile.level / speech_level(audio))

    def _generate(self, phonemes: str, pack: torch.Tensor, prosody: Optional[Prosody] = None) -> np.ndarray:
        return self.pipeline.model(phonemes, pack[len(phonemes) - 1], prosody=prosody).numpy()

    def _profile(self, voice: Union[str, torch.Tensor]) -> VoiceProfile:
        if isinstance(voice, str) and voice in self._profiles:
            return self._profiles[voice]
        pack = self.pipeline.load_voice(voice)
        spoken = self._generate(CALIBRATION, pack)
        whispered = self._generate(CALIBRATION, pack, Prosody(voicing=0.0))
        profile = VoiceProfile(pack, speech_level(spoken), spectral_envelope(whispered))
        if isinstance(voice, str):
            self._profiles[voice] = profile
        return profile
