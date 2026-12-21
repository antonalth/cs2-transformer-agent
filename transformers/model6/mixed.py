"""Globally shuffled replay windows and optional recorded clips, sharded across ranks."""
import json

import numpy as np
import torch

from .data import BITS
from .index import digest
from .subset import load_split


class Permutations:
    """Addressable stream of random permutations, independent of rank and resume point."""
    def __init__(self, size, seed):
        if not size:
            raise ValueError("empty sampling pool")
        self.size, self.seed = size, seed
        self.epoch = None

    def take(self, start, count):
        parts = []
        while count:
            epoch, offset = divmod(start, self.size)
            if epoch != self.epoch:
                self.indices = np.random.default_rng([self.seed, epoch]).permutation(self.size)
                self.epoch = epoch
            n = min(count, self.size-offset)
            parts.append(self.indices[offset:offset+n])
            count -= n
            start += n
        return np.concatenate(parts)


def native_labels(root, sha, ticks=None, ids=None):
    with np.load(root / (sha+".npz"), allow_pickle=False) as z:
        if str(z["sha"]) != sha:
            raise ValueError("native controls do not match scene")
        if ticks is not None:
            np.testing.assert_array_equal(ticks, z["tick"])
            np.testing.assert_array_equal(ids, z["ids"])
        return z["mouse"], z["buttons"], z["tick"], z["ids"]


class Video:
    def __init__(self, directory, native=None):
        self.clips = json.loads((directory / "clips.json").read_text())
        self.rgb, self.mouse, self.keys, self.states = (
            np.load(directory / (key+".npy"), mmap_mode="r", allow_pickle=False)
            for key in ("rgb", "mouse", "keys", "states"))
        n = len(self.clips)
        if (self.rgb.shape != (n, 64, 240, 320, 3) or self.mouse.shape != (n, 64, 2, 2)
                or self.keys.shape != (n, 64, 2, 11) or self.states.shape != (n, 64, 108)):
            raise ValueError("inconsistent video cache")
        if native:
            mouse = np.empty((n, 64, 4, 2), np.float32)
            buttons = np.empty((n, 64, 4), np.uint64)
            for sha in sorted({r[0][0] for r in self.clips}):
                m, k, ticks, ids = native_labels(native, sha)
                for i, ((key, tick, player), _) in enumerate(self.clips):
                    if key != sha:
                        continue
                    rows = np.searchsorted(ticks, tick) + np.arange(64)
                    slot, = np.flatnonzero(ids[rows[0]] == player)
                    np.testing.assert_array_equal(ticks[rows], tick+4*np.arange(64))
                    if not (ids[rows, slot] == player).all():
                        raise ValueError("POV changed inside a clip")
                    mouse[i], buttons[i] = m[rows, slot], k[rows, slot]
            keys = ((buttons[..., None] >> np.asarray(BITS, np.uint64)) & 1).astype(bool)
            np.testing.assert_array_equal(mouse.reshape(n,64,2,2,2).sum(3), self.mouse)
            np.testing.assert_array_equal(keys.reshape(n,64,2,2,11).any(3), self.keys)
            self.mouse, self.keys = mouse, keys


def view_status(status, rows, slots):
    # Only the selected player's HUD is visible. Item IDs for the whole
    # scene go to the renderer exclusively, never to the policy or the HUD.
    selected = status[rows, slots, :6]
    if status.shape[-1] == 6:
        return selected
    return np.concatenate((selected, status[rows, :, 6], status[rows, slots, 7:]), axis=-1)


def replay_status(folder, demo, character=False, viewmodel=False):
    with np.load(folder/f'{demo.sha}.npz', allow_pickle=False) as data:
        np.testing.assert_array_equal(data['tick'], demo.tick)
        np.testing.assert_array_equal(data['ids'], demo.ids)
        status = data['status']
        if status.shape != (*demo.ids.shape, 11 if viewmodel else (7 if character else 6)) or status.dtype != np.int32:
            raise ValueError('bad replay display metadata')
        return status


class Mixed:
    def __init__(self, snapshot, video, batch, real, seed, rank, world, native=None, status=None, character=False, viewmodel=False):
        self.batch, self.real, self.rank, self.world = batch, real, rank, world
        self.identity = digest((snapshot / "manifest.json").read_bytes())
        self.video = None
        if real:
            self.video = Video(video / "train", native)
            self.video_idx = Permutations(len(self.video.clips), seed+1)
            self.identity += ":" + digest((video / "train/clips.json").read_bytes())
            with (video / "dev/clips.json").open() as f:
                dev = {row[0][0] for row in json.load(f)}
            if dev.intersection(row[0][0] for row in self.video.clips):
                raise ValueError("recording split overlap")
        if real < batch:
            # Combine the small snapshot in host RAM. Windows never cross a match boundary.
            demos = list(load_split(snapshot, "train"))
            if status:
                self.status = np.concatenate([replay_status(status, d, character, viewmodel) for d in demos])
            windows, cursor = [], 0
            for demo in demos:
                if native:
                    demo.mouse, demo.buttons, _, _ = native_labels(native, demo.sha, demo.tick, demo.ids)
                windows.append(demo.windows(64) + [cursor, 0])
                cursor += len(demo.tick)
            self.windows = np.concatenate(windows)
            self.scene_idx = Permutations(len(self.windows), seed)
            self.state, self.mouse, self.buttons = (
                np.concatenate([getattr(d, key) for d in demos]) for key in ("state", "mouse", "buttons"))
            self.bits = np.asarray(BITS, np.uint64)

    def get(self, step, *, state_only=False, include_video_states=False, include_status=False):
        """Optionally append recorded states after synthetic states in the same order as labels."""
        def draw(pool, n):
            return pool.take((step*self.world+self.rank)*n, n)
        ns = self.batch-self.real
        states = rgb = None
        mouse, keys = [], []
        if ns:
            choices = self.windows[draw(self.scene_idx, ns)]
            rows = choices[:, :1] + np.arange(64)
            slots = np.broadcast_to(choices[:, 1:], rows.shape)
            states = torch.from_numpy(np.concatenate((self.state[rows], slots[..., None]),
                                                      axis=-1, dtype=np.float32))
            mouse.append(self.mouse[rows, slots])
            keys.append(((self.buttons[rows, slots][..., None] >> self.bits) & 1).astype(bool))
        if self.real:
            idx = draw(self.video_idx, self.real)
            if state_only or include_video_states:
                real_states = torch.from_numpy(self.video.states[idx])
                states = real_states if states is None else torch.cat((states, real_states))
            if not state_only:
                rgb = torch.from_numpy(self.video.rgb[idx])
            mouse.append(self.video.mouse[idx])
            keys.append(self.video.keys[idx])
        batch = states, rgb, torch.from_numpy(np.concatenate(mouse)), torch.from_numpy(np.concatenate(keys))
        if include_status:
            return *batch, torch.from_numpy(view_status(self.status, rows, slots))
        return batch
