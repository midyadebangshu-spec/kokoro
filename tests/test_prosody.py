import pytest
import torch
from kokoro.prosody import Prosody

PRED_DUR = torch.tensor([2, 10, 10, 2])  # start, two phonemes, end
F0 = torch.full((1, 48), 200.0)
F0[:, 4:14] = 160.0
F0[:, 20:24] = 0.0  # unvoiced consonant
ENERGY = torch.zeros(1, 48)


def shape(**edits):
    return Prosody(**edits).for_tokens([True, True]).shape_curves(F0, ENERGY, PRED_DUR)


def test_neutral_prosody_changes_nothing():
    f0, energy = shape()
    assert torch.allclose(f0, F0) and torch.equal(energy, ENERGY)


def test_an_octave_up_doubles_voiced_pitch_only():
    f0, _ = shape(pitch=12.0)
    assert f0[0, 8].item() == pytest.approx(320, rel=1e-3)
    assert (f0[0, 20:24] == 0).all()


def test_zero_range_is_monotone():
    f0, _ = shape(pitch_range=0.0)
    assert f0[0, 8].item() == pytest.approx(200, rel=1e-3)


def test_whisper_affects_only_its_own_phoneme():
    f0, _ = shape(voicing=[1.0, 0.0])
    assert (f0[0, 4:20] > 0).all()
    assert (f0[0, 24:44] == 0).all()


def test_unknown_phonemes_are_dropped_and_ends_stay_neutral():
    aligned = Prosody(pitch=[1.0, 2.0, 3.0]).for_tokens([True, False, True])
    assert aligned.pitch.tolist() == [0, 1, 3, 0]


def test_wrong_length_is_rejected():
    with pytest.raises(ValueError, match='expected one value'):
        Prosody(pitch=[1.0, 2.0]).for_tokens([True])
