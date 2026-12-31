from mahjong.table_memory import TableMemory
from mahjong.tiles import BASIC_TILE_NAMES
KW = dict(lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True, quality_weighting=True,
          live_turn_recovery=True, turn_recover_streak=2, occlude_after=4, live_meld_turn=True,
          live_ambiguity_pass=True, live_flag_release_hits=3, origin_strong_conf=0.80,
          origin_weak_mode=True, live_recovery_require_anchor=True, live_rotation_counting=True,
          live_tracking=True, assoc_margin=0.20, row_box_mode='current', ownership=True)
def bx(i): return [300.+140*i, 300., 380.+140*i, 350.]
B=[bx(i) for i in range(9)]
H13=['1万']*13
def det(box,tile,conf=.95,did='d'):
    return {'box':list(box),'tile':tile,'conf':conf,'det_conf':conf,'cls_tile':tile,'cls_conf':conf,'det_tile':tile,'cls_skipped':False,'det_id':did,'zone':''}
def mk():
    return TableMemory({str(t):4 for t in BASIC_TILE_NAMES}, turn_order=('我','下家','对家','上家'), start_player='我', **KW)
def dump(mem, tag):
    print(tag, 'hint=', mem._hand_hint, 'next=', mem._next_turn, 'certain=', mem._turn_certain, 'last=', mem._last_player)
    for tr in sorted(mem._tracks.values(), key=lambda x:x.track_id):
        print('  tr', tr.track_id, tr.label, 'zone=',tr.zone,'src=',tr.zone_source,'ev_hand=',tr.ev_hand,'confirmed=',tr.confirmed,'decided=',tr.decided,'unc=',tr.zone_uncertain,'first=',round(tr.first_t,2))

print('=== item03 realistic sequence ===')
mem=mk()
for i in range(4):
    mem.update(40+i*0.5, [det(B[0],'西风',did='d0')], fast=False, hand_tiles=H13)
mem.update(44.0,[det(B[0],'西风',did='d0'),det(B[1],'1万',did='d1')],fast=False,hand_tiles=H13,hand_discard='1万')
mem.update(44.5,[det(B[0],'西风',did='d0'),det(B[1],'1万',did='d1')],fast=False,hand_tiles=H13)
dump(mem,'after my anchor')
# keep B0? B0 was base tile with zone det; keep all existing + add new per turn
tiles=[(B[0],'西风','d0'),(B[1],'1万','d1')]
def add(t,tile,did):
    tiles.append((tile,))
seq=[(45.0,'2万','d2'),(46.0,'3万','d3'),(47.0,'4万','d4')]
tt=45.0
for base, tile, did in seq:
    dets=[det(b[0],b[1],did=b[2]) for b in tiles]
    dets.append(det(B[len(tiles)],tile,did=did))
    mem.update(tt, dets, fast=False, hand_tiles=H13)
    mem.update(tt+0.5, dets, fast=False, hand_tiles=H13)
    tiles.append((B[len(tiles)],tile,did))
    tt+=1.0
dump(mem,'after 3 turns (下家/对家/上家)')
# now next == 我
print('hint frame at', tt)
dets=[det(b[0],b[1],did=b[2]) for b in tiles]
mem.update(tt, dets, fast=False, hand_tiles=H13, hand_discard='5万')
# missed my matrix; next player's tile 6万 appears:
dets2=dets+[det(B[len(tiles)],'6万',did='d9')]
mem.update(tt+0.5, dets2, fast=False, hand_tiles=H13)
mem.update(tt+1.0, dets2, fast=False, hand_tiles=H13)
dump(mem,'after missed discard + next player tile 6万')
