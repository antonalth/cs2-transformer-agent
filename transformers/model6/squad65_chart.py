"""Static empirical distributions of 16 Hz player and camera observations."""


def chart(human,cases,kind):
    columns = [('move_hist','Distance moved','Map units', ['2','10','25','50','75','100','125','+']),
               ('camera_hist','Camera travel','Degrees', ['.5','1','2','4','8','16','32','64','128','+']),
               ('key_hist','Movement changes','Count',['0','1','2','3','4','5','6','7','8'])]
    titles = dict(dm='Team deathmatch',late='Late rounds',full='Full 5v5 rounds')
    rows = [('Held-out humans',human,'#158570')]
    for name in ['6.4_oldhud','6.4']:
        if name in cases:
            rows.append(('6.4   '+('original HUD' if name.endswith('oldhud') else 'team HUD'),
                         cases[name]['metrics'],'#64748b'))
    for tag,color,caption in [('ppo','#cc642d','PPO'),('anchor','#475bc1','Replay'),
                              ('retain','#7543a1','Matched')]:
        for role,role_name in [('solo','Individual'),('team','Team')]:
            for loss,loss_name in [('base','base'),('rich','rich')]:
                key = f'{role}_{loss}_{tag}'
                if key in cases:
                    rows.append((f'{caption}   {role_name} / {loss_name}',cases[key]['metrics'],color))
    height = 216+len(rows)*84
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="{height}" viewBox="0 0 1160 {height}">',
           '<rect width="100%" height="100%" fill="#ffffff"/>',
           '<g font-family="DejaVu Sans, sans-serif" fill="#19273b">']
    def label(x,y,s,size=14,color='#19273b',weight='normal',anchor='start'):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{weight}" fill="{color}">{s}</text>')
    label(26,38,'Model 6.5   /   '+titles[kind],24,weight='bold')
    label(26,66,'Share of half-second windows per bin. Each column uses the same scale down all rows.',15)
    for c,(key,title,unit,ticks) in enumerate(columns):
        x = 274+c*292
        scale = max(max(m['distributions'][key]) for _,m,_ in rows)
        label(x,103,title,16,weight='bold')
        label(x,123,f'{unit}   ·   scale to {scale:.0%}',12,'#53647b')
        for r,(name,stats,color) in enumerate(rows):
            y = 201+84*r
            if c==0:
                label(26,y-28,name,15,color,'bold')
                label(26,y-8,f"{stats['reversals_s']:.2f} reversals/s   ·   {stats['camera_deg_s']:.1f}°/s",13,'#53647b')
            w = 264/len(ticks)
            for i,v in enumerate(stats['distributions'][key]):
                bar = 59*v/scale
                out.append(f'<rect x="{x+i*w:.1f}" y="{y-bar:.1f}" width="{w-3:.1f}" '
                           f'height="{bar:.1f}" fill="{color}"><title>{v:.1%}</title></rect>')
            out.append(f'<path d="M{x} {y}h264" stroke="#d1d9e3"/>')
        for i,tick in enumerate(ticks):
            label(x+(i+.5)*w-1,y+18,tick,11,anchor='middle')
    label(26,height-28,'Distance and angle labels are bin upper bounds. + indicates overflow. Human examples come from competitive rounds.',13,'#53647b')
    return '\n'.join(out+['</g></svg>'])
