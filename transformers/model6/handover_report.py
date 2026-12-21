"""Summarize paired starts, resampling whole match series for uncertainty."""

import json
from pathlib import Path
import numpy as np

OUT = Path('/out')


def main():
    z = np.load(OUT / 'results.npz')
    info = json.loads(str(z['info']))
    assert len({(c['sha'], c['round']) for c in info}) == len(info)
    series = [c['series'] for c in info]
    diffs = z['diff']
    print('RGB handover per-channel error (0 to 255)', np.percentile(diffs, [0, 50, 95, 100]))
    result = dict(
        model_sha=str(z['model_sha']),
        demos=len({c['sha'] for c in info}),
        duels=len(info),
        series=len(set(series)),
        mean_pixel_error=float(diffs.mean()),
    )
    for stage in ('demo', 'human'):
        valid = z[stage + '_valid']
        assert len(set(z[stage + '_sha'][valid])) == valid.sum()
        _, ids = np.unique(np.array(series)[valid], return_inverse=True)
        n = np.bincount(ids)
        idx = np.random.default_rng(6).integers(len(n), size=(10000, len(n)))

        def paired(d):
            b = np.bincount(ids, weights=d)[idx].sum(1) / n[idx].sum(1)
            return [float(d.mean()), *np.quantile(b, [0.025, 0.975]).tolist()]

        result[stage] = dict(n=int(valid.sum()), excluded=int((~valid).sum()))
        for name in ('cold', 'previous', 'quarter', 'warm', 'idle', 'native'):
            a = z[stage + '_' + name][valid]
            assert np.isfinite(a).all() and (a[:, 0] > 0).all() and (a[:, 0] <= 192).all()
            r = dict(
                wins=int(a[:, 1].sum()),
                losses=int(a[:, 2].sum()),
                unresolved=int(len(a) - a[:, 8].sum()),
                primary=int(a[:, 5].sum()),
                primary250=int(a[:, 6].sum()),
                camera250=float(a[:, 4].mean()),
                camera250median=float(np.median(a[:, 4])),
                camera_first_frame=float(a[:, 9].mean()),
                camera_rate=float(a[:, 3].sum() * 64 / a[:, 0].sum()),
                movement=float(a[:, 7].sum() / a[:, 0].sum()),
                seconds=float(np.median(a[:, 0]) / 64),
            )
            result[stage][name] = r
            print(stage, name, r)
        warm = z[stage + '_warm'][valid]
        for name in ('cold', 'previous', 'quarter'):
            diff = warm - z[stage + '_' + name][valid]
            result[stage]['warm_minus_' + name] = {
                k: paired(diff[:, i]) for k, i in (('win_rate', 1), ('primary_rate', 5), ('camera250', 4))
            }
            print(name, result[stage]['warm_minus_' + name])
        windows = []
        for start, end, col in ((0, 16, 4), (16, 32, 10), (32, 64, 11), (64, 128, 12)):
            group = ['cold', 'previous', 'quarter', 'warm']
            paired_live = valid & np.logical_and.reduce([z[stage + '_' + k][:, 0] >= end for k in group])
            if not paired_live.any():
                continue
            windows.append(
                dict(
                    from_ms=start * 1000 / 64,
                    to_ms=end * 1000 / 64,
                    paired_n=int(paired_live.sum()),
                    camera_deg_per_second={
                        k: float(z[stage + '_' + k][paired_live, col].mean() * 64 / (end - start))
                        for k in group
                    },
                )
            )
        result[stage]['windows'] = windows
        result[stage]['warm_win_ticks'] = warm[warm[:, 1] == 1, 0].astype(int).tolist()
        group = ['cold', 'previous', 'quarter', 'warm']
        full_second = valid & np.logical_and.reduce([z[stage + '_' + k][:, 0] >= 64 for k in group])
        result[stage]['first_second'] = {
            'n': int(full_second.sum()),
            'windows_ms': [[0, 250], [250, 500], [500, 1000]],
            'camera_deg_per_second': (
                {
                    k: (z[stage + '_' + k][full_second][:, [4, 10, 11]].mean(0) * [4, 4, 2]).tolist()
                    for k in group
                }
                if full_second.any()
                else {}
            ),
        }
        print(stage, windows)
    result['notes'] = [
        'Both stages use the same selected rounds, so their counts cannot be added.',
        'demo starts 250 ms before a recorded primary onset. human starts after 250 ms of native replay controls.',
        'previous retains one earlier frame. quarter retains four. warm retains 128 frames in demo and 132 in human.',
        'Paired estimates give mean, lower and upper 95% limits from a series bootstrap.',
        'Camera movement is the sum of absolute yaw and pitch deltas in degrees up to termination.',
        'Episodes end on termination or after 192 post-handover ticks (3 seconds).',
    ]
    (OUT / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
