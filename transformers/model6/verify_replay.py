"""Cross-check raw demo scenes and labels against independently stored SQLite rows."""
import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np

from .index import connect
from .render import Replay
from .data import BITS, KEYS


def check(root, demo, scene):
    replay = Replay(scene)
    errors, mouse_errors, key_errors = [], [], []
    windows = replay.windows(64)
    with closing(connect(root, demo)) as db:
        for rnd in np.unique(replay.round):
            choices = np.flatnonzero(replay.round == rnd)
            for i in choices[::max(1, len(choices)//5)][:5]:
                tick = int(replay.tick[i])
                rows = db.execute("""SELECT tick,steamid,position_x,position_y,position_z,mouse_x,mouse_y,
                                     keyboard_input FROM player WHERE tick BETWEEN ? AND ?""", (tick, tick+4))
                lookup = {(t, sid): v for t, sid, *v in rows}
                for slot in np.flatnonzero(replay.valid[i].all(-1)):
                    sid = int(replay.ids[i, slot])
                    past = lookup[tick, sid]
                    errors.append(np.max(np.abs(replay.state[i, slot*9:slot*9+3]-past[:3])))
                    for action in (0, 1):
                        a, b = [lookup[tick+2*action+j, sid] for j in (1, 2)]
                        delta = np.add(a[3:5], b[3:5])
                        mouse_errors.append(np.max(abs(delta - replay.mouse[i, slot, action])))
                        keys = set((a[5]+","+b[5]).split(","))
                        bits = int(replay.buttons[i, slot, action])
                        key_errors.append(any(bool(bits & (1<<bit)) != (name in keys)
                                              for name, bit in zip(KEYS, BITS, strict=True)))
    print(json.dumps(dict(demo=demo, windows_4s=len(windows), checks=len(errors),
                          position_max=float(max(errors)), mouse_max=float(max(mouse_errors)),
                          mouse_over_001=int(np.sum(np.array(mouse_errors) > .01)),
                          key_mismatches=sum(key_errors))))
    if not errors or max(errors) > .01 or max(mouse_errors) > .01 or any(key_errors):
        raise ValueError("replay diverges from SQLite")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("demo")
    p.add_argument("scene", type=Path)
    check(**vars(p.parse_args()))
