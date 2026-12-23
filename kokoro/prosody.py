"""Inference-time prosody edits for KModel. No weights are changed.

Kokoro predicts three explicit signals before it decodes any audio: a duration
per phoneme, a pitch (F0) curve and an energy curve. `Prosody` describes edits
to those signals, and `KModel` applies them between prediction and decoding.
"""
from dataclasses import dataclass, fields
from typing import List, Union
import torch
import torch.nn.functional as F

PerPhoneme = Union[float, List[float], torch.Tensor]

# The predictor emits two pitch/energy values per duration frame.
CURVE_STEPS_PER_FRAME = 2
# Predicted F0 below this is treated as unvoiced and left alone.
MIN_VOICED_HZ = 40.0


@dataclass
class Prosody:
    """Each field is one number for the whole input, or one value per phoneme.

    duration:    multiplier on phoneme length (2.0 = twice as long)
    pitch:       shift in semitones
    pitch_range: multiplier on pitch movement around the speaker's median
                 (0 = monotone, 1 = unchanged, >1 = more animated)
    energy:      offset added to the predicted energy curve; a subtle effect,
                 about half a dB per unit
    voicing:     1 = normal voice, 0 = whisper (pitch removed, so the decoder
                 is driven by its noise source instead of its harmonic source).
                 Some buzz remains; `air.whisper` removes it.
    """
    duration: PerPhoneme = 1.0
    pitch: PerPhoneme = 0.0
    pitch_range: PerPhoneme = 1.0
    energy: PerPhoneme = 0.0
    voicing: PerPhoneme = 1.0

    def for_tokens(self, keep: List[bool]) -> 'Prosody':
        """Align to model input ids: drop phonemes the vocabulary does not
        contain, and pad for the boundary token at each end."""
        aligned = {}
        for field in fields(self):
            value = torch.as_tensor(getattr(self, field.name), dtype=torch.float32)
            if value.ndim == 0:
                value = value.expand(len(keep))
            if value.shape != (len(keep),):
                raise ValueError(
                    f'Prosody.{field.name} has shape {tuple(value.shape)}, expected one value '
                    f'for each of the {len(keep)} phonemes')
            value = value[torch.tensor(keep, dtype=torch.bool)]
            neutral = torch.tensor([field.default], dtype=torch.float32)
            aligned[field.name] = torch.cat([neutral, value, neutral])
        return Prosody(**aligned)

    def scale_duration(self, duration: torch.Tensor) -> torch.Tensor:
        return duration * self.duration.to(duration.device)

    def shape_curves(self, f0: torch.Tensor, energy: torch.Tensor, pred_dur: torch.Tensor):
        """Apply pitch, energy and voicing edits to (1, steps) curves."""
        steps = pred_dur.reshape(-1) * CURVE_STEPS_PER_FRAME

        def curve(values: torch.Tensor) -> torch.Tensor:
            return torch.repeat_interleave(values.to(f0.device), steps).unsqueeze(0)

        def smooth(values: torch.Tensor, width: int = 9) -> torch.Tensor:
            # Glide between phonemes; a step in pitch or energy is audible.
            padded = F.pad(values.unsqueeze(1), (width // 2, width // 2), mode='replicate')
            return F.avg_pool1d(padded, width, stride=1).squeeze(1)

        voiced = f0 > MIN_VOICED_HZ
        if voiced.any():
            median = f0[voiced].median()
            movement = (f0.clamp(min=MIN_VOICED_HZ) / median) ** smooth(curve(self.pitch_range))
            shifted = median * movement * 2 ** (smooth(curve(self.pitch)) / 12)
            f0 = torch.where(voiced, shifted, f0)
        f0 = torch.where(curve(self.voicing) >= 0.5, f0, torch.zeros_like(f0))
        return f0, energy + smooth(curve(self.energy))
