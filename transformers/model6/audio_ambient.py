"""Optional 24 kHz stereo room tone for the seven maps.

One supplied outdoor bed per map, with no music, speech or discrete event
tracks selected. The matching event files are in soundevents/ambience. Ancient
uses Aztec's jungle exterior as a proxy because only an Ancient Night event
file was supplied. The beds don't switch at interior or acoustic boundaries.

Pack with `PYTHONPATH=/tools:/code python -m model6.audio_ambient` inside the
bank build container. /sounds is the private supplied root, and the separate
output directory is /work/audio/ambient. The event mixer never loads these
files unless the caller also opts into Ambient.
"""

import json
from pathlib import Path

import numpy as np

from .audio_mixer import RATE, SAMPLES


TRACKS = {
    "de_dust2": ("dust2.outdoors.wind_sand", "dust2/wind_sand_01.wav"),
    "de_inferno": ("inferno.Outside.Exterior", "inferno/exterior_07.wav"),
    "de_mirage": ("mirage.Outside.CTSpawn.LightWind", "common/wind/desert_lp_04_light_wind.mp3"),
    "de_nuke": ("nuke.roof.exterior", "nuke/exterior_10.wav"),
    "de_ancient": ("aztec.BombsiteA.Exterior", "aztec2/jungle_mex_exterior_02.wav"),
    "de_anubis": ("anubis.CTSpawn.Nature_01", "anubis/anubis_cricketwind_01.mp3"),
    "de_overpass": ("overpass.Park.Fountain.TreeSway", "common/wind/wind_tree_01.mp3"),
}


def build(root, out):
    from model7_audio_bank import decode

    out.mkdir(exist_ok=True, parents=True)
    entries = {}
    for name, (event, file) in TRACKS.items():
        pcm = decode(root / "sounds/ambient" / file, 1.0)[:2]
        pcm -= pcm.mean(axis=-1, keepdims=True)
        if pcm.shape[1] < RATE or np.array_equal(*pcm):
            raise ValueError(f"{file} is too short or lacks stereo")
        # Equal-power crossfade between the last and first 100 ms. Append a
        # guard block to keep every wraparound read contiguous.
        n = RATE // 10
        phi = np.linspace(0, np.pi / 2, n, dtype=np.float32)
        pcm[:, :n] = pcm[:, -n:] * np.cos(phi) + pcm[:, :n] * np.sin(phi)
        pcm = pcm[:, :-n]
        rms = np.sqrt(np.mean(pcm**2))
        if not rms > 0:
            raise ValueError(f"silent bed {file}")
        pcm /= rms
        path = out / (name + ".npy")
        with path.with_suffix(".tmp").open("wb") as f:
            np.save(f, np.ascontiguousarray(np.concatenate([pcm, pcm[:, :SAMPLES]], axis=-1)))
        path.with_suffix(".tmp").replace(path)
        entries[name] = dict(event=event, source=file, seconds=pcm.shape[1] / RATE)
        print(name, entries[name])
    (out / "index.json").write_text(json.dumps(entries, indent=2))


class Ambient:
    """Add an RMS-normalized map bed in place, resetting each seat at respawn."""

    def __init__(self, path, name, seats=5, db=-59, seed=0):
        if name not in TRACKS or not np.isfinite(db):
            raise ValueError("invalid ambient map or dBFS")
        self.bed = np.load(Path(path) / (name + ".npy"), mmap_mode="r")
        self.period = self.bed.shape[-1] - SAMPLES
        if self.bed.shape[0] != 2 or not 1 <= seats <= self.period:
            raise ValueError("invalid stereo loop or seat count")
        self.gain = np.float32(10.0 ** (db / 20))
        start = np.random.default_rng(seed).integers(self.period)
        self.initial = (start + np.arange(seats) * self.period // seats) % self.period
        self.reset()

    def reset(self):
        self.phase = self.initial.copy()

    def add(self, pcm, live=None, fresh=None, enclosure=None):
        if pcm.shape != (len(self.phase), 2, SAMPLES):
            raise ValueError("expected one stereo tick per seat")
        for i, pos in enumerate(self.phase):
            if fresh is not None and fresh[i]:
                pos = self.initial[i]
            if live is not None and not live[i]:
                self.phase[i] = self.initial[i]
                continue
            gain = self.gain if enclosure is None else self.gain*(1.-.40*enclosure[i])
            pcm[i] += gain * self.bed[:, pos : pos + SAMPLES]
            self.phase[i] = (pos + SAMPLES) % self.period
        np.clip(pcm, -1.0, 1.0, out=pcm)
        return pcm


if __name__ == "__main__":
    build(Path("/sounds"), Path("/work/audio/ambient"))
