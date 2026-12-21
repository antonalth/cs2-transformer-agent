"""Pair captured RGB samples with the private client's actual four tick events."""
import base64
import io
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image


def extract(root):
    server = (root/'server.log').read_text()
    start = int(re.search(r'Match \d+ start (\d+)',server)[1])
    with np.load(root/'trace.npz',allow_pickle=False) as t:
        images = t['rgb']
        plans, confidence = t['plans'], t['confidence']
        events = t['events']
        stamps = t['frame_ns']
        records = []
        for image,idx in zip(images,t['picture_index']):
            stamp = stamps[idx]
            lo,hi = np.searchsorted(events['frame'], [stamp,stamp+1])
            matched = events[lo:hi]
            if matched['tick'].tolist()!=[0,1,2,3]:
                continue
            elapsed = (stamp/1e6-start)/1000
            name = ('AK','Glock','AWP','Scout')[int(elapsed//150)]
            picture = io.BytesIO()
            Image.fromarray(image).save(picture,format='JPEG',quality=90)
            rows = [[round(float(x),3),round(float(y),3),int(e['dx']),int(e['dy']),int(e['keys'])]
                    for (x,y,*_),e in zip(plans[idx],matched)]
            records.append(dict(jpeg=base64.b64encode(picture.getvalue()).decode(),
                                ms=round((matched[0]['sent']-stamp)/1e6,2),
                                clock=f'{int(elapsed//60):02}:{int(elapsed%60):02}',
                                gear=name,actions=rows,score=float(confidence[idx])))
    return records


if __name__=='__main__':
    root, dest = map(Path,sys.argv[1:])
    rows = extract(root)
    template = Path(__file__).with_name('replay.html').read_text()
    def render(entries):
        return template.replace('>[]</script>', '>'+json.dumps(entries,separators=(',',':'))+'</script>')
    selected = [max(group,key=lambda r:r['score']) for group in np.array_split(rows,16)]
    fragment = render(selected)
    assert len(fragment.encode())<1_000_000
    (dest/'seat-samples.html').write_text(fragment)
    prefix = Path(__file__).with_name('replay-head.txt').read_text()
    (dest/'seat-replay.html').write_text(prefix+render(rows))
    print(len(rows),'complete sampled plans;',len(fragment.encode()),'bytes in preview')
