"""Prepare the local 24 kHz Model 7 sound bank. Never distribute the derived samples.

Run bash tools/model7_audio_bank.sh [new-output-dir] for both Docker stages and tests.
The first stage needs libmysofa and a SOFA file, the second numpy, scipy and PyAV.
The intermediate directional filters use the MIT KEMAR measurements by Bill
Gardner and Keith Martin, MIT Media Lab, 1994 (MIT-KEMAR attribution).
"""

import argparse
import ctypes as C
import json
import math
import re
from pathlib import Path

RATE, EL, AZ, TAPS = 24000, 19, 72, 96


def hrtf(args):
    """Render a 5° × 10° head-relative grid into two FIRs per direction."""
    lib = C.CDLL(args.library)
    lib.mysofa_open.argtypes = [C.c_char_p, C.c_float, C.POINTER(C.c_int), C.POINTER(C.c_int)]
    lib.mysofa_open.restype = C.c_void_p
    lib.mysofa_getfilter_float.argtypes = (
        [C.c_void_p] + [C.c_float] * 3 + [C.POINTER(C.c_float)] * 4
    )
    lib.mysofa_getfilter_float.restype = None
    lib.mysofa_close.argtypes = [C.c_void_p]
    lib.mysofa_close.restype = None
    n, err = C.c_int(), C.c_int()
    ptr = lib.mysofa_open(str(args.sofa).encode(), RATE, C.byref(n), C.byref(err))
    if not ptr:
        raise RuntimeError(f"mysofa_open failed with error {err.value}")
    ir = [(C.c_float * n.value)() for _ in range(2)]
    delay = [C.c_float(), C.c_float()]
    try:
        with (args.out / "kemar.f32").open("wb") as f:
            for e in range(EL):
                el = math.radians(e * 10 - 90)
                for a in range(AZ):
                    az = math.radians(a * 5)
                    # SOFA X is ahead, Y left, Z up.
                    lib.mysofa_getfilter_float(
                        ptr,
                        math.cos(el) * math.cos(az),
                        math.cos(el) * math.sin(az),
                        math.sin(el),
                        *ir,
                        *delay,
                    )
                    for h, d in zip(ir, delay):
                        pad = round(RATE * d.value)
                        if pad < 0 or pad >= TAPS:
                            raise ValueError(f"Unsupported HRTF delay {pad}")
                        f.write((bytes(4 * pad) + bytes(h))[: 4 * TAPS].ljust(4 * TAPS, b"\0"))
    finally:
        lib.mysofa_close(ptr)
    print(f"{EL*AZ} KEMAR directions, {n.value} taps truncated to {TAPS}")


def field(block, name, default=None):
    """Read scalars and arrays from the flat exported sound event blocks."""
    match = re.search(r"(?m)^\s*" + name + r"\s*=\s*(\[(?:[^\[\]]|\[[^\]]*\])*\]|[^\n]+)", block)
    return default if match is None else match[1].strip().strip('"')


def event_defs(root):
    events = {}
    for kind in ("weapons", "player", "footsteps"):
        src = (root / "soundevents" / f"game_sounds_{kind}.vsndevts").read_text()
        for name, body in re.findall(r"(?ms)^\t([\w.]+)\s*=\s*\{(.*?)^\t\}", src):
            events[name.lower()] = body
    return events


def surfaces(root):
    src = (root / "scripts" / "surfaceproperties_footsteps.txt").read_text()
    out = {}
    for team in ("ct", "t"):
        body = re.search(r"(?ms)^\t" + team + r"_player\s*=\s*\{(.*?)^\t\}", src)[1]
        for block in re.findall(r"\{([^{}]+)\}", body):
            surf = field(block, "surfacePropertyName")
            name = field(block, "walkleft")
            if surf and name:
                out[team + "/" + surf.lower()] = name.lower()
    return out


def curve(body):
    arr = field(body, "distance_volume_mapping_curve", "")
    pts = []
    for row in re.findall(r"\[([^\[\]]+)\]", arr):
        x, y, *_ = [float(v) for v in row.split(",") if v.strip()]
        pts.append([x, y])
    return pts


def decode(path, pitch):
    import numpy as np
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    if path.suffix == ".wav":
        rate, x = wavfile.read(path)
        if x.dtype != np.int16:
            raise ValueError(f"{path} expected PCM16, got {x.dtype}")
        x = x.astype(np.float32) / 32768
        if x.ndim == 1:
            x = x[:, None]
    else:
        import av

        with av.open(str(path)) as f:
            stream = f.streams.audio[0]
            rate = stream.rate
            convert = av.AudioResampler(format="fltp", layout="stereo", rate=rate)
            x = np.concatenate(
                [g.to_ndarray() for frame in f.decode(stream) for g in convert.resample(frame)],
                axis=-1,
            ).T
    # Pitch as requested by the event at build time keeps playback inexpensive.
    from fractions import Fraction

    factor = Fraction(RATE / (rate * pitch)).limit_denominator(2048)
    x = resample_poly(x, factor.numerator, factor.denominator, axis=0).T
    if len(x) == 1:
        x = np.repeat(x, 2, axis=0)
    if len(x) != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError(f"Bad sample {path}")
    return np.vstack([x, x.mean(axis=0)]).astype(np.float32)


def build(args):
    import numpy as np
    from model6.audio_mixer import SHOTS, EFFECTS

    if (args.out / "pcm.npy").exists():
        raise FileExistsError("Refusing to truncate mapped PCM. Use a new --out directory.")
    src = event_defs(args.root)
    requested = set(EFFECTS.values()) | set(SHOTS.values())
    requested.update(["weapon_usp.single", "weapon_m4a1.single"])
    for k in src:
        if k.endswith(
            (
                ".stepleft",
                ".clipin",
                ".clipout",
                ".boltback",
                ".boltforward",
                ".boltpull",
                ".draw",
                ".zoom",
                ".zoomout",
            )
        ):
            requested.add(k)
    paths = {
        str(f.relative_to(args.root).with_suffix("")).lower(): f
        for f in (args.root / "sounds").rglob("*")
        if f.suffix.lower() in (".wav", ".mp3")
    }
    clips, missing, rows = {}, set(), {}
    width = 0

    def add(name):
        nonlocal width
        if name in rows:
            return
        if name not in src:
            missing.add(name)
            return
        body = src[name]
        pitch = float(field(body, "pitch", "1"))
        samples = []
        refs = re.findall(r'"?(sounds/[^"\s]+)\.vsnd', field(body, "vsnd_files_track_01", ""))
        for ref in refs:
            path = paths.get(ref.lower())
            if path is None:
                missing.add(ref)
                continue
            key = path, pitch
            if key not in clips:
                wave = decode(path, pitch)
                clips[key] = (width + TAPS, wave)
                width += wave.shape[-1] + TAPS * 2
            pos, wave = clips[key]
            samples.append([pos, wave.shape[-1]])
        children = re.findall(r"[\w.]+distant", field(body, "soundevent_01", "").lower())
        rows[name] = dict(
            clips=samples,
            distance=curve(body),
            volume=float(field(body, "volume", "1")),
            occlusion=float(field(body, "occlusion_intensity", "0.5")),
            delay=round(RATE * float(field(body, "delay", "0"))),
            children=children,
        )
        for child in children:
            add(child)

    for name in sorted(requested):
        add(name)
    for name in list(SHOTS.values()) + list(EFFECTS.values()):
        if not rows.get(name, {}).get("clips"):
            missing.add(name)
    if missing:
        raise ValueError(
            f"{len(missing)} missing sound references, including {sorted(missing)[:20]}"
        )
    h = np.fromfile(args.out / "kemar.f32", dtype="<f4").reshape(EL, AZ, 2, TAPS)
    if not np.isfinite(h).all() or np.linalg.norm(h, axis=-1).min() < 0.005:
        raise ValueError("bad KEMAR grid")
    # Preserve directional differences with one global energy scale.
    h /= np.sqrt(np.mean(np.sum(h * h, axis=-1)))
    h[..., -12:] *= np.linspace(1.0, 0.0, 12)
    np.save(args.out / "hrtf.npy", h)
    print(
        "HRTF right-ear / left-ear peak indices for source left", np.abs(h[9, 18, ::-1]).argmax(-1)
    )
    pcm = np.lib.format.open_memmap(
        args.out / "pcm.npy", mode="w+", dtype=np.float32, shape=(3, width)
    )
    for pos, wave in clips.values():
        pcm[:, pos : pos + wave.shape[-1]] = wave
    pcm.flush()
    manifest = dict(
        rate=RATE,
        events=rows,
        surfaces=surfaces(args.root),
        hrtf="Bill Gardner and Keith Martin, MIT Media Lab, KEMAR 1994",
    )
    (args.out / "index.json").write_text(json.dumps(manifest, sort_keys=True, indent=2))
    print(
        len(clips),
        "unique clips",
        len(rows),
        "events",
        len(manifest["surfaces"]),
        "surfaces",
        pcm.nbytes / 1e6,
        "MB",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["hrtf", "build"])
    p.add_argument("--root", type=Path, default=Path("/sounds"))
    p.add_argument("--out", type=Path, default=Path("/work/audio"))
    p.add_argument("--library", default="libmysofa.so.1")
    p.add_argument("--sofa", type=Path, default=Path("/usr/share/libmysofa/default.sofa"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    (hrtf if args.stage == "hrtf" else build)(args)
