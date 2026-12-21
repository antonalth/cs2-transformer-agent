"""Private Gamescope seat. Only deliver the named game's live, server-leased packets."""
import ctypes as c
import math
import os
from pathlib import Path
import signal
import struct
import time

ROOT = Path('/frames/seat')
KEYS = ('a', 'd', 'w', 's', 'space', 'Control_L', 'Shift_L', 'e', 'r')
COUNT_DEG = 2 * .022


def unpack(active, command, now):
    if len(active) != 16 or len(command) != 192:
        return None
    clock, lease = struct.unpack('<qq', active)
    stamp, token = struct.unpack_from('<qq', command)
    if not lease or token != lease or not 0 <= now//1000000-clock < 85 or not 0 <= now-stamp < 125000000:
        return None
    ticks = list(struct.iter_unpack('<11f', command[16:]))
    if any(not all(map(math.isfinite, row)) or max(abs(row[0]), abs(row[1])) > 30.001 or
           any(v not in (0, 1, 2) for v in row[2:4]) or any(v not in (0, 1) for v in row[4:]) for row in ticks):
        return None
    return lease, stamp, ticks


def translate(row, residual):
    # The existing wire schema is left-positive yaw and upward elevation.
    x, y = (-row[0]/COUNT_DEG + residual[0], -row[1]/COUNT_DEG + residual[1])
    dx, dy = round(x), round(y)
    buttons = (row[2] == 1, row[2] == 2, row[3] == 1, row[3] == 2, *map(bool, row[4:]))
    return dx, dy, buttons, (x-dx, y-dy)


class Game:
    def __init__(self):
        # The login desktop is on a different X server. Never use $DISPLAY.
        self.x, self.xt = c.CDLL("libX11.so.6"), c.CDLL("libXtst.so.6")
        self.x.XOpenDisplay.restype = c.c_void_p
        self.d = c.c_void_p(self.x.XOpenDisplay(b":0"))
        if not self.d:
            raise RuntimeError("no dedicated game display")
        self.codes = [self.x.XKeysymToKeycode(self.d, self.x.XStringToKeysym(k.encode())) & 255 for k in KEYS]
        if not all(self.codes):
            raise RuntimeError("missing game key")
        self.window = c.c_ulong()
        self.buttons = (False,)*11
        self.residual = (0.,0.)

    def focused(self):
        window = c.c_ulong()
        self.x.XGetInputFocus(self.d, c.byref(window), c.byref(c.c_int()))
        if window.value < 2:
            return False
        if window.value != self.window.value:
            # Only bind to the private CS2 window. Losing focus never redirects inputs.
            import subprocess
            env = dict(os.environ, DISPLAY=':0')
            def query(op):
                return subprocess.check_output(['xdotool',op,str(window.value)],env=env,timeout=1).strip()
            try:
                if query('getwindowclassname') != b'cs2':
                    return False
                pid = int(query('getwindowpid'))
                args = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
                if b'-insecure' not in args or b'arena_join.cfg' not in args:
                    return False
                self.window = window
            except (OSError, ValueError, subprocess.SubprocessError):
                return False
        return True

    def send(self, row=None):
        dx,dy,buttons,self.residual = translate(row or (0,)*11, self.residual if row else (0.,0.))
        if dx or dy:
            self.xt.XTestFakeRelativeMotionEvent(self.d, dx, dy, 0)
        for i,(before,down) in enumerate(zip(self.buttons,buttons)):
            if before == down:
                continue
            if i < len(self.codes):
                self.xt.XTestFakeKeyEvent(self.d, self.codes[i], int(down), 0)
            else:
                self.xt.XTestFakeButtonEvent(self.d, (1,3)[i-len(self.codes)], int(down), 0)
        self.x.XFlush(self.d)
        self.buttons = buttons
        return dx,dy,sum(int(b)<<i for i,b in enumerate(buttons))


def read(name):
    try:
        return (ROOT/name).read_bytes()
    except FileNotFoundError:
        return b''


def main():
    def stop(*_):
        raise SystemExit
    signal.signal(signal.SIGTERM,stop)
    game = Game()
    trace = (ROOT/'events').open('wb', buffering=0)
    last = seat = index = count = 0
    due = 0
    try:
        while True:
            time.sleep(.00065)
            now = time.monotonic_ns()
            packet = unpack(read('active'), read('command'), now)
            if packet is None:
                if seat:
                    game.send()
                    seat = 0
                time.sleep(.002)
                continue
            lease, stamp, actions = packet
            if lease != seat:
                if not game.focused():
                    time.sleep(.025)
                    continue
                game.send()
                seat, last = lease, 0
                print('Live player window',game.window.value,flush=True)
            if stamp > last:
                last, index, due = stamp, 0, now
            if now < due or index >= 4 or stamp != last:
                continue
            if not game.focused():
                game.send()
                seat = 0
                continue
            dx,dy,keys = game.send(actions[index])
            now = time.monotonic_ns()
            trace.write(struct.pack('<qqiiii',stamp,now,index,dx,dy,keys))
            count += 1
            index += 1
            due += 15625000
            tmp = ROOT/'ack.tmp'
            tmp.write_bytes(struct.pack('<qqqq',now,lease,stamp,count))
            tmp.replace(ROOT/'ack')
    finally:
        game.send()
        trace.close()


if __name__ == '__main__':
    main()
