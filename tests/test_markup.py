import pytest
from kokoro.markup import Event, MarkupError, Speech, parse

MOODS = ('neutral', 'sad', 'whisper')


def test_plain_text_is_one_span():
    assert parse('Hello there.', MOODS) == [Speech('Hello there.', 'neutral')]


def test_events_split_speech_and_carry_seconds():
    assert parse('One. [pause:0.8] Two [breath]', MOODS) == [
        Speech('One. ', 'neutral'), Event('pause', 0.8), Speech(' Two ', 'neutral'), Event('breath')]


def test_inner_mood_wins_then_outer_resumes():
    assert parse('[sad]a [whisper]b[/whisper] c[/sad] d', MOODS) == [
        Speech('a ', 'sad'), Speech('b', 'whisper'), Speech(' c', 'sad'), Speech(' d', 'neutral')]


def test_unclosed_mood_runs_to_the_end():
    assert parse('a [sad]b', MOODS) == [Speech('a ', 'neutral'), Speech('b', 'sad')]


def test_misaki_links_and_unknown_brackets_are_left_alone():
    text = '[Kokoro](/kˈOkəɹO/) said [sic] [sad](+1) so.'
    assert parse(text, MOODS) == [Speech(text, 'neutral')]


@pytest.mark.parametrize('text', ['a[/sad]', '[sad]a[/whisper]', 'a[/breath]', '[sad:2]a'])
def test_malformed_markup_is_rejected(text):
    with pytest.raises(MarkupError):
        parse(text, MOODS)
