"""Measure input to visible motion on the private game capture."""
import argparse
import mmap
import struct
import time
import numpy as np
from policy import FRAME, COMMAND, command_packet, target


def collect(zoom=False):
    with FRAME.open("rb") as f:
        frames = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    samples, moves = [], []
    last = seat = phase = 0
    start = due = time.monotonic()
    while time.monotonic() - start < 16:
        time.sleep(.001)
        stamp = struct.unpack_from("<Q", frames)[0]
        if stamp <= last or not 0 <= time.monotonic_ns() - stamp < 60_000_000:
            continue
        img = np.frombuffer(frames, np.uint8, offset=8).reshape((240,320,3))[52:164,80:240,1].copy()
        if stamp != struct.unpack_from("<Q", frames)[0]:
            continue
        last = stamp
        token = target()
        if token != seat:
            seat, phase = token, 0
        if not seat:
            continue
        samples.append((stamp, seat, img))
        if time.monotonic() < due:
            continue
        due = max(due + 1/16, time.monotonic())
        act = np.zeros((1,4,11), np.float32)
        if zoom and phase == 22:
            act[0, :2, 10] = 1
        offset = 30 if zoom else 10
        if phase >= offset and phase % 10 == 0:
            i = (phase-offset)//10
            axis, direction = (i // 2) % 2, 1 - 2*(i % 2)
            act[0, :, axis] = direction  # four native ticks of one degree
            moves.append((len(samples)-1, time.monotonic_ns(), axis, direction))
        tmp = COMMAND.with_suffix(".tmp")
        tmp.write_bytes(command_packet(stamp, seat, act))
        tmp.replace(COMMAND)
        phase += 1
    return samples, moves


def analyze(samples, moves):
    window = np.outer(np.hanning(112), np.hanning(160))
    def fft(a):
        return np.fft.rfft2(window*(a-a.mean()))
    result = [[], []]
    for i, t, axis, sign in moves:
        _, seat, base = samples[i]
        ref = fft(base).conj()
        trace = []
        for stamp, token, frame in samples[i+1:]:
            dt = (stamp-t)/1e6
            if token != seat or dt > 475:
                break
            cross = ref * fft(frame)
            xcorr = np.fft.irfft2(cross / np.maximum(np.abs(cross), 1e-6))
            y, x = np.unravel_index(xcorr.argmax(), xcorr.shape)
            dx, dy = (int(x)+80)%160-80, (int(y)+56)%112-56
            trace.append((dt, (-dx,dy)[axis]*sign))
        if len(trace) < 14:
            continue
        end = np.median([d for _, d in trace[-6:]])
        if abs(end) < 5 or abs(end) > 40:
            continue
        first = next((dt for dt,d in trace if d*np.sign(end) >= 2), None)
        half = next((dt for dt,d in trace if d*np.sign(end) >= abs(end)*.5), None)
        if first is not None and half is not None:
            result[axis].append([first, half, end])
    for name, rows in zip(("horizontal", "vertical"), result):
        print(name, len(rows), "valid turns. Median onset ms, halfway ms, signed image travel px:",
              np.median(rows, axis=0).round(1) if rows else "unresolved",
              "p95 onset ms", round(np.percentile(rows,95,axis=0)[0],1) if rows else "-")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--zoom", action="store_true")
    analyze(*collect(parser.parse_args().zoom))
