from mahjong.live_hand_evidence import HandEvidenceTracker
from mahjong.tm_hand_lock import HandLock
def det(box,tile,conf=.95,did='d'):
    return {'box':list(box),'tile':tile,'conf':conf,'det_conf':conf,'cls_tile':tile,'cls_conf':conf,'det_tile':tile,'cls_skipped':False,'det_id':did,'zone':'我'}
def rows(tiles, y=500):
    return [det([100+60*i, y, 150+60*i, y+70], t, did='d%d'%i) for i,t in enumerate(tiles)]
A=['1万']*13
B=['9万']+A[1:]
tr=HandEvidenceTracker(); hl=HandLock(); hl.reset(A, locked=True)
for k in range(4):
    tr.update(10+k*0.5, rows(A), observe=True, frame_h=720)
    hl.update(10+k*0.5, rows(A))
print('init: hl locked', hl.locked, len(hl.tiles))
# user manually corrects hand via POST /hand: hand_lock.reset(B), hand_stab.reset(B), but v2 hand_tracker NOT reset
hl.reset(B, locked=True)
print('manual lock set:', hl.tiles[:2], len(hl.tiles))
for k in range(5):
    t=12+k*0.5
    r=tr.update(t, rows(B), observe=True, frame_h=720)
    d=r.get('discard')
    print('frame',k,'reason',r['reason'],'discard',d,'stable',r['stable_obs'])
    if d:
        ok=hl.apply_discard(t,d)
        print('  apply_discard ->', ok, 'hl len', len(hl.tiles), '9万 in hl?', '9万' in hl.tiles, '1万 in hl?', '1万' in hl.tiles)
        tr.reset(hl.tiles)
