"""Expression markup: `[whisper]like this[/whisper]`, `[breath]`, `[pause:0.8]`."""
from dataclasses import dataclass
from typing import Collection, List, Optional, Union
import re

EVENTS = ('pause', 'breath', 'exhale', 'sigh', 'gasp', 'laugh', 'hmm')

# `(?!\()` leaves misaki's own `[word](/phonemes/)` links untouched.
TAG = re.compile(r'\[(/?)([a-z_]+)(?::\s*(\d*\.?\d+)\s*s?)?\](?!\()', re.IGNORECASE)


@dataclass
class Speech:
    text: str
    mood: str


@dataclass
class Event:
    kind: str
    seconds: Optional[float] = None


class MarkupError(ValueError):
    pass


def parse(text: str, moods: Collection[str], default_mood: str = 'neutral') -> List[Union[Speech, Event]]:
    """Split marked-up text into speech spans and events.

    A mood stays on until its closing tag or the end of the text, and the
    innermost mood wins. Bracketed words that are neither a mood nor an event
    are ordinary text and stay in the speech.
    """
    items: List[Union[Speech, Event]] = []
    open_moods = [default_mood]
    pending = ''

    def flush():
        nonlocal pending
        if pending.strip():
            items.append(Speech(pending, open_moods[-1]))
        pending = ''

    position = 0
    for tag in TAG.finditer(text):
        closing, name, seconds = tag.group(1), tag.group(2).lower(), tag.group(3)
        if name not in moods and name not in EVENTS:
            continue
        pending += text[position:tag.start()]
        position = tag.end()
        if name in EVENTS:
            if closing:
                raise MarkupError(f'[{name}] is a single sound and takes no closing tag')
            flush()
            items.append(Event(name, float(seconds) if seconds else None))
        elif seconds:
            raise MarkupError(f'[{name}] is a mood and takes no duration: {tag.group(0)}')
        elif not closing:
            flush()
            open_moods.append(name)
        else:
            if len(open_moods) == 1 or open_moods[-1] != name:
                raise MarkupError(f'{tag.group(0)} does not match the open mood '
                                  f'({open_moods[-1] if len(open_moods) > 1 else "none"})')
            flush()
            open_moods.pop()
    pending += text[position:]
    flush()
    return items
