"""One recording per sequence. Frame indices refer to the 32 Hz source."""
import json
from contextlib import closing

import av
import numpy as np

from .index import connect

MOVE = ("IN_MOVELEFT", "IN_MOVERIGHT", "IN_FORWARD", "IN_BACK")
BUTTONS = ("IN_JUMP", "IN_DUCK", "IN_SPEED", "IN_USE", "IN_RELOAD", "IN_ATTACK", "IN_ATTACK2")
KEYS = MOVE + BUTTONS
BITS = (9, 10, 3, 4, 1, 2, 16, 5, 13, 0, 11)


def recordings(work, split, map_name=None):
    with (work / "recordings.jsonl").open() as f:
        for line in f:
            rec = json.loads(line)
            if rec["split"] == split and (not map_name or rec["map"] == map_name):
                yield rec


def ticks(root, rec, lo, hi):
    """Absolute demo ticks [lo, hi). Gaps stay invalid, even between matching rows."""
    mouse = np.full((hi - lo, 2), np.nan, np.float32)
    keys = np.zeros((hi - lo, len(KEYS)), bool)
    with closing(connect(root, rec["demo"])) as db:
        rows = db.execute("""SELECT tick,mouse_x,mouse_y,keyboard_input,playername FROM player
                             WHERE tick>=? AND tick<? AND steamid=? ORDER BY tick""",
                          (max(lo, rec["start"]), min(hi, rec["stop"]), rec["steamid"]))
        for tick, x, y, kb, name in rows:
            if name != rec["player"]:
                raise ValueError(f"player changed at {tick} in {rec['video']}")
            mouse[tick-lo] = (x, y)
            actions = set((kb or "").split(","))
            keys[tick-lo] = [key in actions for key in KEYS]
    return mouse, keys


def frames(path, first, n, width=320, height=240, fmt="rgb24", stride=1):
    """Seek to a preceding keyframe, verify every PTS against the recording clock."""
    data = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        if stream.average_rate != 32:
            raise ValueError(f"unexpected rate {stream.average_rate} in {path}")
        pts0 = stream.start_time or 0
        container.seek(pts0 + int(first / (32 * stream.time_base)), stream=stream)
        for frame in container.decode(stream):
            i = (frame.pts - pts0) * stream.time_base * 32
            if i < first:
                continue
            if i != first + len(data) * stride:
                if i.denominator == 1 and (i-first) % stride:
                    continue
                raise ValueError(f"unexpected frame {i} in {path}")
            data.append(frame.to_ndarray(width=width, height=height, format=fmt))
            if len(data) == n:
                break
        if len(data) != n:
            raise ValueError(f"short recording {path}, got {len(data)} of {n}")
        return np.stack(data), stream.frames


def audio_window(wav, sample_rate, frame_index, length):
    """Stereo [2,N]. Return only samples preceding the frame, never pad from the future."""
    end = int(frame_index) * sample_rate // 32
    if end < length or end > wav.shape[1]:
        return np.zeros((2, length), np.float32), False
    return wav[:, end-length:end], True


def clip(root, rec, first, n, width=320, height=240):
    """16 Hz RGB and preceding 62.5 ms of stereo, independently resampled per frame."""
    import wave
    from scipy.signal import resample

    path = root / rec["video"]
    rgb, _ = frames(path, first, n, width, height, stride=2)
    with wave.open(str(path.with_suffix(".wav")), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth()) != (2, 2):
            raise ValueError(f"expected stereo PCM16 in {path}")
        rate = wav.getframerate()
        signal = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").reshape(-1, 2).T
    chunks, available = [], []
    for frame in range(first, first + n*2, 2):
        chunk, ok = audio_window(signal, rate, frame, rate//16)
        chunks.append(resample(chunk.astype(np.float32)/32768, 1500, axis=-1))
        available.append(ok)
    return rgb, np.stack(chunks), np.array(available)
