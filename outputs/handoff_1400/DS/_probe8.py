from mahjong.live_hand_evidence import HandEvidenceTracker
def det(box,tile,conf=.95,did='d',zone='我'):
    return {'box':list(box),'tile':tile,'conf':conf,'det_conf':conf,'cls_tile':tile,'cls_conf':conf,'det_tile':tile,'cls_skipped':False,'det_id':did,'zone':zone}
def rows(tiles, y=500):
    return [det([100+60*i, y, 150+60*i, y+70], t, did='d%d'%i) for i,t in enumerate(tiles)]
tr=HandEvidenceTracker()
tilesA=['1万']*13
for k in range(4):
    r=tr.update(10+k*0.5, rows(tilesA), observe=True, frame_h=720)
print('init:', r.get('reason'), r.get('discard'), len(r.get('tiles',[])), r.get('stable_obs'), 'current', len(tr.current))
# manual hand correction -> user sets hand to B (13 tiles of 2万)
tilesB=['2万']*13
for k in range(4):
    r=tr.update(12+k*0.5, rows(tilesB), observe=True, frame_h=720)
    print('manual B frame',k,'reason=',r.get('reason'),'discard=',r.get('discard'),'n=',len(r.get('tiles',[])),'stable=',r.get('stable_obs'),'current0=', (tr.current or [''])[0], len(tr.current))
# If hand_lock was reset to B, next frames show B... tracker's current still A => state_reset maybe emitted? check
