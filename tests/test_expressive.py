"""Pipeline logic with a stand-in model, so no download is needed."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from kokoro import ExpressivePipeline, KModel

FRAMES = 6


class FakeModel:
    vocab = {c: i + 1 for i, c in enumerate("abcdefghijklmnopqrstuvwxyz ,.!?ˈˌəɑʌ")}

    def __init__(self):
        self.calls = []

    def __call__(self, phonemes, style, speed=1, return_output=False, prosody=None):
        self.calls.append((phonemes, prosody))
        loud = np.array([0.0] + [0.0 if p in ' ,.!?' else 0.3 for p in phonemes] + [0.0])
        audio = np.repeat(loud, FRAMES * 600) * np.sin(np.arange(len(loud) * FRAMES * 600) * 0.06)
        audio = torch.from_numpy(audio.astype(np.float32))
        return KModel.Output(audio, torch.full((len(loud),), FRAMES)) if return_output else audio


@pytest.fixture
def speak():
    pipeline = SimpleNamespace(
        model=FakeModel(), lang_code='e', g2p=lambda text: (text.lower().strip(), None),
        load_voice=lambda voice: torch.zeros(510, 1, 256))
    return ExpressivePipeline(pipeline)


def spoken(speak):
    return [phonemes for phonemes, _ in speak.pipeline.model.calls[2:]]  # the first two calls calibrate the voice


def test_plain_text_is_passed_through_untouched(speak):
    audio = speak.render('hello there.', 'v', natural=False)
    assert spoken(speak) == ['hello there.']
    assert len(audio) == (len('hello there.') + 2) * FRAMES * 600


def test_pause_adds_its_length(speak):
    plain = speak.render('one. two.', 'v', natural=False)
    paused = speak.render('one. [pause:1] two.', 'v', natural=False)
    assert len(paused) - len(plain) == 24000


def test_event_between_words_gets_a_gap(speak):
    speak.render('one [breath] two', 'v', natural=False)
    assert spoken(speak) == ['one, two']


def test_moods_reach_only_their_own_words(speak):
    speak.render('one [whisper]two[/whisper] six', 'v', natural=False)
    phonemes, prosody = speak.pipeline.model.calls[-1]
    assert phonemes == 'one two six'
    assert prosody.voicing == [1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]


def test_sounds_alone_need_no_words(speak):
    assert len(speak.render('[breath]', 'v')) > 4800


def test_long_text_breathes_and_the_seed_makes_it_repeatable(speak):
    text = 'this is a long sentence to say aloud. ' * 6
    plain, one, again, other = (speak.render(text, 'v', natural=n, seed=s)
                                for n, s in ((False, 0), (True, 1), (True, 1), (True, 2)))
    assert len(one) > len(plain) + 24000
    assert np.array_equal(one, again)
    assert len(one) != len(other)


def test_long_text_keeps_every_word_and_event(speak):
    text = 'alpha beta gamma. ' * 40 + '[pause:2] omega.'
    results = list(speak(text, 'v', natural=False))
    assert len(results) > 1
    assert ' '.join(r.phonemes for r in results) == ('alpha beta gamma. ' * 40 + 'omega.')
    frames = sum(len(r.phonemes) + 2 for r in results) * FRAMES * 600
    assert sum(len(r.audio) for r in results) == frames + 48000


def test_unknown_mood_lists_the_choices(speak):
    with pytest.raises(ValueError, match='whisper'):
        speak.render('hi', 'v', mood='hapy')


def test_volume_and_whisper_stay_inside_their_span(speak):
    plain = speak.render('one two six', 'v', natural=False)
    mixed = speak.render('one [whisper]two[/whisper] six', 'v', natural=False)
    phoneme = FRAMES * 600
    assert np.allclose(plain[:phoneme * 3], mixed[:phoneme * 3])       # "one"
    assert np.allclose(plain[phoneme * 9:], mixed[phoneme * 9:])       # "six"
    assert not np.allclose(plain[phoneme * 5:phoneme * 8], mixed[phoneme * 5:phoneme * 8], atol=0.01)
