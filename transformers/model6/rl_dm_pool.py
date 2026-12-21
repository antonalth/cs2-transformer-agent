"""Combine independent full-match evaluation batches from the same frozen policy."""
import argparse
import json

from .rl_dm_score import summarize
from .rl_pilot import OUT


def pool(base, name, batches):
    if not batches or not all(i.isidentifier() for i in [name, *batches]):
        raise ValueError('supply simple run names')
    metadata, seeds, links = None, [], []
    for batch in batches:
        origin = base/batch
        cfg = json.loads((origin/'run.json').read_text())
        if not (cfg['solo'] and cfg['duration'] == 60 and cfg['camera_trace']
                and (origin/'score.json').exists()):
            raise ValueError('expected complete solo matches with camera traces')
        current = cfg.pop('seeds')
        for k in ('name', 'bundle', 'video', 'camera', 'sources'):
            cfg.pop(k, None)
        if metadata is None:
            metadata = cfg
        elif metadata != cfg:
            raise ValueError('cannot mix policies or simulator settings')
        for seed in current:
            if seed in seeds:
                raise ValueError('overlapping evaluation seeds')
            seeds.append(seed)
            files = [f'{seed}.json', f'{seed}.npz']
            if cfg.get('probe'):
                files.append(f'{seed}-memory.json')
            for file in files:
                src = origin/file
                if not src.is_file():
                    raise ValueError(f'missing data for {batch} seed {seed}')
                links.append(src)
    root = base/name
    root.mkdir(exist_ok=False)
    for path in links:
        (root/path.name).hardlink_to(path)
    metadata.update(name=name, seeds=seeds, sources=batches, video=False, camera=0, bundle=False)
    (root/'run.json').write_text(json.dumps(metadata, indent=2))
    summarize(root, list(map(str, seeds)), seats=1, duration=60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('sources', nargs='+')
    args = parser.parse_args()
    pool(OUT/'persistent', args.name, args.sources)
