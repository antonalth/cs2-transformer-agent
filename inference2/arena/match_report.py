"""Parse a single server-clocked match. No native scores or kills during warmup."""
from collections import Counter
import json
from pathlib import Path
import re
import sys


def latency(path):
    import numpy as np
    with np.load(path,allow_pickle=False) as t:
        frames, sent, events = t['frame_ns'], t['sent_ns'], t['events']
        starts = events[events['tick']==0]
        index = np.searchsorted(frames, starts['frame'])
        if (not len(index) or not np.all(np.diff(index)>0)
                or not np.array_equal(frames[index],starts['frame']) or not t['issued'][index].all()):
            raise ValueError('inconsistent direct input trace')
        def ms(delta):
            return np.round(np.percentile(delta/1e6,[50,95,99]),3).tolist()
        return dict(decisions=len(frames), issued=int(t['issued'].sum()), delivered=len(starts),
                    ticks=len(events), pictures=len(t['rgb']), percentiles=[50,95,99],
                    frame_to_packet_ms=ms(sent[index]-frames[index]),
                    packet_to_flush_ms=ms(starts['sent']-sent[index]),
                    frame_to_flush_ms=ms(starts['sent']-starts['frame']))


def report(root):
    policy = (root/'policy.log').read_text()
    checkpoint = re.search(r'Policy ready (\S+) server control', policy)[1]
    result = re.search(r'Match finished (\d+)', policy)
    if not result:
        raise ValueError('incomplete policy run')
    key = result[1]
    active = began = ended = False
    direct = False
    roster = {}
    kit = None
    loadouts = Counter()
    kit_stats = {}
    totals = Counter()
    for line in (root/'server.log').read_text().splitlines():
        if f'Match {key} start' in line:
            began = True
            start = int(line.split()[-2])
        elif began and f'Match {key} ' in line:
            elapsed, ticks = map(int, line.split()[-2:])
            ended = True
            break
        elif began and 'Acquired slot' in line:
            direct |= 'physical client' in line
            if active:
                raise ValueError('duplicate ownership')
            active = True
        elif active and '[Arena] Loadout ' in line:
            counts = {k:int(v) for k,v in re.findall(r'(\w+)=(\d+)', line)}
            loadouts.update(counts)
            kit = max(counts, key=counts.get, default='none')
        elif began and 'Player summary' in line:
            roster = {k:int(v) for k,v in re.findall(r'(\w+)=(\d+)', line)}
        elif began and ('Released native bot' in line or 'Released player' in line):
            if not active:
                raise ValueError('missing ownership interval')
            values = Counter({k:int(v) for k,v in re.findall(r'(\w+)=(\d+)', line)})
            values['intervals'] = 1
            totals.update(values)
            kit_stats.setdefault(kit or 'none', Counter()).update(values)
            active, kit = False, None
    if active or not ended or abs(ticks-38400) > 128 or not totals['plans']:
        raise ValueError('incomplete server match')
    if direct and (roster.get('roster')!=24 or roster.get('full')!=roster.get('samples')
                   or roster.get('samples',0)<597):
        raise ValueError('incomplete 24-player roster')
    trace = root/'trace.npz'
    return dict(checkpoint=checkpoint, ticks=ticks, elapsed_s=(elapsed-start)/1000,
                timing=latency(trace) if direct and trace.exists() else None,
                client='player' if direct else 'observer', roster=roster,
                totals=totals, active_s=(totals['applied']+(0 if direct else totals['idle']))/64,
                kd=totals['K']/totals['D'] if totals['D'] else None,
                loadout_samples=loadouts, by_main_item=kit_stats)


if __name__ == '__main__':
    print(json.dumps(report(Path(sys.argv[1])), indent=2))
