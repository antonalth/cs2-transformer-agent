"""Episode boundaries and opponent schedule for synchronous 60-second team DM."""
from dataclasses import dataclass

import numpy as np

from .rl_density import lives, spawn_stats
from .team_env import contacts

FRAMES = 60*16
DEFAULT_SEATS = 12
# Preferred spawn spacing and opposing bot reaction ticks. Offset faster
# opponent responses with more separation later in the curriculum.
LEVELS = ((480, 80), (600, 44), (800, 12))


@dataclass(frozen=True)
class Schedule:
    seats: int
    warmup: int
    fixed_spacing: int | None = None

    def __post_init__(self):
        if not (5 <= self.seats <= 15 and self.warmup > 0
                and (self.fixed_spacing is None or 0 <= self.fixed_spacing <= 4096)):
            raise ValueError('invalid deathmatch settings')

    def settings(self, active):
        """Apply at a fresh episode. Each stage gets one third of the DM budget."""
        spacing, ticks = LEVELS[min(len(LEVELS)-1, active*len(LEVELS)//self.warmup)]
        return (spacing if self.fixed_spacing is None else self.fixed_spacing), ticks


class EpisodeStats:
    """Finish cross-update traces before computing contact and survival rates."""
    def __init__(self, players):
        self.data = np.empty((FRAMES, players, 6), np.float32)
        self.offset = 0

    def append(self, chunk, reaction, spacing):
        if len(chunk) > FRAMES or chunk.shape[1:] != self.data.shape[1:]:
            raise ValueError('invalid deathmatch segment')
        boundary = min(FRAMES-self.offset, len(chunk))
        self.data[self.offset:self.offset+boundary] = chunk[:boundary]
        self.offset += boundary
        if self.offset < FRAMES:
            return None
        stats = dict(reaction_ticks=reaction, spacing=spacing, **contacts(self.data),
                     **lives(self.data), **spawn_stats(self.data))
        self.offset = len(chunk)-boundary
        self.data[:self.offset] = chunk[boundary:]
        return stats
