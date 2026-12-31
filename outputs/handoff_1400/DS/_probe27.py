from mahjong.table_memory import TableMemory
from mahjong.tiles import BASIC_TILE_NAMES
KW = dict(lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True, quality_weighting=True,
          live_turn_recovery=True, turn_recover_streak=2, occlude_after=4, live_meld_turn=True,
          live_ambiguity_pass=True, live_flag_release_hits=3, origin_strong_conf=0.80,
          origin_weak_mode=True, live_recovery_require_anchor=True, live_rotation_counting=True,
          live_tracking=True, assoc_margin=0.20, row_box_mode='current', ownership=True)
def bx(i): return [300.+140*i, 300., 380.+140*i, 350.]
H13=['1万']*13
def det(box,tile,conf=.95,did='d'):
    return {'box':list(box),'tile':tile,'conf':conf,'det_conf':conf,'cls_tile':tile,'cls_conf':conf,'det_tile':tile,'cls_skipped':False,'det_id':did,'zone':''}
def mk():
    return TableMemory({str(t):4 for t in BASIC_TILE_NAMES}, turn_order=('我','下家','对家','上家'), start_player='我', **KW)
mem=mk()
for i in range(4):
    mem.update(40+i*0.5, [det(bx(0),'西风',did='d0')], fast=False, hand_tiles=H13)
mem.update(42.0,[det(bx(0),'西风',did='d0'),det(bx(1),'1万',did='d1')],fast=False,hand_tiles=H13,hand_discard='1万')
mem.update(42.5,[det(bx(0),'西风',did='d0'),det(bx(1),'1万',did='d1')],fast=False,hand_tiles=H13)
# turns: 下家 2万, 对家 3万, 上家 4万
dets=[det(bx(0),'西风',did='d0'),det(bx(1),'1万',did='d1')]
for tile,did,t0 in (('2万','d2',43.0),('3万','d3',44.0),('4万','d4',45.0)):
    dets = dets + [det(bx(len(dets)),tile,did=did)]
    mem.update(t0,dets,fast=False,hand_tiles=H13)
    mem.update(t0+0.5,dets,fast=False,hand_tiles=H13)
print('before my turn: next=',mem._next_turn,'certain=',mem._turn_certain)
# my turn at 46.0: 5万 + hint
dets2 = dets + [det(bx(len(dets)),'5万',did='d5')]
mem.update(46.0,dets2,fast=False,hand_tiles=H13,hand_discard='5万')
mem.update(46.5,dets2,fast=False,hand_tiles=H13)
print('after my turn: next=',mem._next_turn,'certain=',mem._turn_certain,'hint=',mem._hand_hint)
for tr in sorted(mem._tracks.values(), key=lambda x:x.seq):
    print(' ',tr.track_id,tr.label,tr.zone,tr.zone_source,tr.ev_hand)
# next 下家 6万
dets3 = dets2 + [det(bx(len(dets2)),'6万',did='d6')]
mem.update(47.0,dets3,fast=False,hand_tiles=H13)
mem.update(47.5,dets3,fast=False,hand_tiles=H13)
print('after 下家 6万: next=',mem._next_turn,'hint=',mem._hand_hint)
for tr in sorted(mem._tracks.values(), key=lambda x:x.seq):
    print(' ',tr.track_id,tr.label,tr.zone,tr.zone_source,tr.ev_hand)
