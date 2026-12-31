from mahjong.live_hand_evidence import HandEvidenceTracker
def det(box,tile,conf=.95,did='d',zone='我'):
    return {'box':list(box),'tile':tile,'conf':conf,'det_conf':conf,'cls_tile':tile,'cls_conf':conf,'det_tile':tile,'cls_skipped':False,'det_id':did,'zone':zone}
def rows(tiles, y=500):
    return [det([100+60*i, y, 150+60*i, y+70], t, did='d%d'%i) for i,t in enumerate(tiles)]
tr=HandEvidenceTracker()
tilesA=['1万','1万','1万','1万','1万','1万','1万','1万','1万','1万','1万','1万','1万']
for k in range(4):
    r=tr.update(10+k*0.5, rows(tilesA), observe=True, frame_h=720)
print('init:', r.get('reason'), 'stable=', r.get('stable_obs'), 'n=', len(tr.current))
# manual correction: user replaces one tile: 1万 -> 9万 (1换1)
tilesB=['9万']+tilesA[1:]
for k in range(5):
    r=tr.update(12+k*0.5, rows(tilesB), observe=True, frame_h=720)
    print('frame',k,'reason=',r.get('reason'),'discard=',r.get('discard'),'obs=',r.get('stable_obs'))
