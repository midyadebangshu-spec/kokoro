import numpy as np
from kokoro.splice import Insert, chunk_spans, cut_point, insert_audio, phoneme_edges


def test_chunks_cover_everything_and_prefer_sentence_ends():
    text = 'aaaa. bbbb, cccc dddd. eeee'
    spans = chunk_spans(text, 14)
    assert ''.join(text[a:b] for a, b in spans) == text
    assert all(b - a <= 14 for a, b in spans)
    assert text[slice(*spans[0])] == 'aaaa.'


def test_chunks_without_any_break_are_hard_split():
    assert chunk_spans('a' * 25, 10) == [(0, 10), (10, 20), (20, 25)]


def test_edges_skip_the_boundary_tokens():
    assert phoneme_edges(np.array([2, 3, 4, 1])).tolist() == [1200, 3000, 5400]


def test_cut_lands_in_the_silence_between_words():
    # loud "a", then ", " whose first part is still loud, then silence, then loud "b"
    pred_dur = np.array([1, 10, 5, 5, 10, 1])
    audio = np.ones(32 * 600, dtype=np.float32)
    audio[9000:12000] = 0
    cut = cut_point(audio, 'a, b', phoneme_edges(pred_dur), 2)
    assert 9000 < cut < 12000


def test_inserting_adds_exactly_the_inserted_length_and_no_click():
    audio = np.ones(4800, dtype=np.float32)
    out = insert_audio(audio, [Insert(2400, np.zeros(1000, dtype=np.float32))])
    assert len(out) == 5800
    assert np.abs(np.diff(out)).max() < 0.02


def test_no_inserts_returns_the_audio_unchanged():
    audio = np.random.default_rng(0).normal(size=1000).astype(np.float32)
    assert np.array_equal(insert_audio(audio, []), audio)
