"""Aggregate clip interventions and export compact attention maps for inspection."""

import base64
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path('/out')


def export():
    z = np.load(OUT / 'maps.npz')
    out = []
    for i, name in enumerate(z['name']):
        b = io.BytesIO()
        Image.fromarray(z['image'][i].astype('uint8')).save(b, format='JPEG', quality=87)
        p = z['pool'][i].reshape(24, 15, 20)
        a = [p.mean(0), *p, *z['regional'][i]]
        effects = [z[x + '_' + y][i] for x in ('both', 'visual') for y in ('turn', 'move', 'press')]

        def encode(t):
            m = float(t.max())
            q = np.rint(255 * np.sqrt(t / max(m, 1e-12))).astype('uint8')
            return [round(m, 7), base64.b64encode(q.tobytes()).decode()]

        out.append(
            dict(
                name=str(name),
                jpg=base64.b64encode(b.getvalue()).decode(),
                maps=[encode(t) for t in a + effects],
            )
        )
    (OUT / 'inline.json').write_text(json.dumps(out, separators=(',', ':'), ensure_ascii=False))
    return float(z['err'].max())


def aggregate():
    data = json.loads((OUT / 'metrics.json').read_text())
    _, ids = np.unique(data['demos'], return_inverse=True)
    counts = np.bincount(ids)
    idx = np.random.default_rng(61).integers(len(counts), size=(10000, len(counts)))

    def diff(a):
        res = np.bincount(ids, weights=a)[idx].sum(1) / counts[idx].sum(1)
        return [a.mean(), *np.quantile(res, [0.025, 0.975])]

    rows = data['rows']
    obs = {
        k: np.array([[r[k][key] for key in ('drift', 'movement', 'turn_per_second')] for r in rows])
        for k in rows[0]
    }
    for f in ('heads', 'queries', 'bands'):
        r = json.loads((OUT / (f + '.json')).read_text())
        for k in r[0]:
            arr = np.array([v[k] for v in r])
            if k in obs:
                np.testing.assert_allclose(arr, obs[k], atol=0.00001)
            obs[k] = arr
    summary = {}
    for k, a in obs.items():
        delta = a - obs['intact']
        summary[k] = dict(
            drift=a[:, 0].mean(),
            move=a[:, 1].mean(),
            camera=a[:, 2].mean(),
            drift_delta=diff(delta[:, 0]),
            move_pp_delta=diff(delta[:, 1] * 100),
        )
    weights = np.load(OUT / 'weights.npz')
    p = weights['pool'].mean(0)
    t = weights['temporal'].mean(0)
    result = dict(
        sha=data['sha256'],
        clips=len(rows),
        matches=len(counts),
        scores=summary,
        spatial_frames=60 * len(rows),
        pool_edge_mass=p[:, :, [0, -1]].sum((-1, -2)).tolist(),
        pool_center_mass=p[:, :, 5:10, 7:13].sum((-1, -2)).tolist(),
        temporal_bins=data['bins'],
        temporal_layers=t.mean(1).tolist(),
        temporal_heads=t.tolist(),
        max_unmodified_cache_difference_deg=export(),
        delta_order=['paired mean', '2.5% quantile', '97.5% quantile'],
    )
    (OUT / 'summary.json').write_text(json.dumps(result, allow_nan=False, indent=2))
    for k in (
        'no_motion',
        'no_grid_flow',
        'no_global_flow',
        'no_regions',
        'context1',
        'stale_motion',
        'layer4head8',
        'window256',
        'window64',
        'window4',
        'pool6',
        'h6q2',
        'edges_h6q2',
        'edges_both',
        'middle_both',
        'middle_visual',
        'middle_motion',
    ):
        r = summary[k]
        print(k, np.round(r['drift_delta'], 4), np.round(r['move_pp_delta'], 3))
    return p, t, summary


def figure(p, t, s):
    paper = '#f9fafc'
    ink = '#142336'
    secondary = '#455c72'
    teal = '#037767'
    im = Image.new('RGB', (1400, 1150), paper)
    d = ImageDraw.Draw(im)

    def tx(x, y, val, size=20, color=ink, strong=False, anchor='lm'):
        typ = 'SemiBold' if strong else 'Medium'
        f = ImageFont.truetype('/fonts/Inter-' + typ + '.otf', size)
        d.text((x, y), val, font=f, anchor=anchor, fill=color)

    def heat(x):
        a = np.array([[239, 244, 249], [167, 213, 225], [60, 160, 169], [6, 99, 114], [13, 48, 74]])
        w = np.clip(x, 0, 1) * 4
        q = min(int(w), 3)
        return tuple((a[q] + (w - q) * (a[q + 1] - a[q])).astype(int))

    tx(56, 44, 'MODEL 6.1     /     EPOCH 2     /     4,320 DECISIONS', 19, teal, True)
    tx(56, 100, 'Where visual head 6 reads the frame', 39, ink, True)
    tx(
        56,
        152,
        'Each cell is one 16 × 16 patch. Shared scale relative to uniform attention, clipped at 8×.',
        22,
        secondary,
    )
    for col in range(3):
        x = 56 + col * 440
        tx(x, 211, 'Query ' + str(col + 1), 23, ink, True)
        for (i, j), v in np.ndenumerate(p[5, col]):
            px, py = x + 20 * j, 241 + 20 * i
            d.rectangle((px, py, px + 19, py + 19), fill=heat(v * 300 / 8))
        r = s['h6q' + str(col + 1)]
        tx(x, 576, f"Edge rows    {100*p[5,col,[0,-1]].sum():.1f}%", 20, secondary)
        tx(x, 610, f"Movement change    {r['move_pp_delta'][0]:+.2f} pp", 20, ink, True)
    tx(
        56,
        657,
        'Change after disabling each query’s contribution from head 6. Edge rows cover 13.3% of the image.',
        21,
        secondary,
    )
    d.line((56, 696, 1344, 696), fill='#cdd9e2', width=2)
    tx(56, 744, 'Attention to frames at least 16 seconds old', 32, ink, True)
    tx(
        56,
        792,
        'Share of decision-token attention by temporal layer and head, averaged over 72 recordings.',
        21,
        secondary,
    )
    for j in range(8):
        tx(176 + 78 * j, 840, f'H{j+1}', 16, secondary, True, 'mm')
    for i in range(8):
        y = 862 + 32 * i
        tx(56, y + 14, f'Layer {i+1}', 16, secondary)
        for j in range(8):
            v = t[i, j, -1]
            x = 138 + 78 * j
            d.rectangle((x, y, x + 75, y + 29), fill=heat(v))
            tx(x + 38, y + 15, f'{v*100:.0f}%', 16, ink if v < 0.47 else paper, True, 'mm')
    tx(824, 886, 'Layer 4, head 8', 24, teal, True)
    tx(824, 941, f'{100*t[3,7,-1]:.1f}% on older frames', 30, ink, True)
    tx(824, 1004, 'Removing this head changed the', 22, secondary)
    tx(824, 1037, 'mean 250 ms camera error by', 22, secondary)
    tx(824, 1080, f"{s['layer4head8']['drift_delta'][0]:+.4f}°.", 28, ink, True)
    im.save(OUT / 'attention.png')


if __name__ == '__main__':
    figure(*aggregate())
