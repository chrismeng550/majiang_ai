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
def dump(mem, tag):
    print(tag, 'hint=', mem._hand_hint, 'next=', mem._next_turn, 'certain=', mem._turn_certain, 'anchored=', mem._anchored, 'last=', mem._last_player)
    for tr in sorted(mem._tracks.values(), key=lambda x:x.track_id):
        print('  tr', tr.track_id, tr.label, 'zone=',tr.zone,'src=',tr.zone_source,'ev_hand=',tr.ev_hand,'decided=',tr.decided,'unc=',tr.zone_uncertain)

mem=mk()
# chain start: no hand; third tiles turn_recovered requires anchored; give anchor via hand at 41 then continue turns; create uncertainty by one tile with pending_association? simpler: force _turn_certain False via manual set after recovery to emulate conflict
for i in range(4):
    mem.update(40+i*0.5, [det(bx(0),'西风',did='d0')], fast=False, hand_tiles=H13)
# hand anchor at 42
mem.update(42.0,[det(bx(0),'西风',did='d0'),det(bx(1),'1万',did='d1')],fast=False,hand_tiles=H13,hand_discard='1万')
mem.update(42.5,[det(bx(0),'西风',did='d0'),det(bx(1),'1万',did='d1')],fast=False,hand_tiles=H13)
dump(mem,'anchor 我')
# 下家 at 43, 对家 at 44, 上家 at 45
dets=[det(bx(0),'西风',did='d0'),det(bx(1),'1万',did='d1'),det(bx(2),'2万',did='d2')]
for k,t in enumerate((43.0,43.5)):
    mem.update(t,dets,fast=False,hand_tiles=H13)
dets.append(det(bx(3),'3万',did='d3'))
for k,t in enumerate((44.0,44.5)):
    mem.update(t,dets,fast=False,hand_tiles=H13)
dets.append(det(bx(4),'4万',did='d4'))
for k,t in enumerate((45.0,45.5)):
    mem.update(t,dets,fast=False,hand_tiles=H13)
dump(mem,'after 下家/对家/上家')
# Now simulate uncertainty: a collision tile incoming? skip; emulate stale turn_certain False, hint arrives out of turn
mem._turn_certain = False
# my turn should be next (next_turn=我). An out-of-turn tile? let's set expected via next_turn 我 anyway. Try hint at a tile when next_turn != 我 and turn_certain False:
# add 5万 tile by 我? Actually if my tile arrives with hint and turn_certain False -> hand override -> me/hand and _reattribute (next 下家) - same as expected 我.
# For rewind: set next_turn=对家 (as if a stale counter) and drop hint from previous frame, then my hand anchor at expected mismatch with turn_certain False.
mem._turn_certain=False; mem._next_turn='对家'; mem._last_player='下家'
dets.append(det(bx(5),'5万',did='d5'))
mem.update(46.0,dets,fast=False,hand_tiles=H13,hand_discard='5万')
mem.update(46.5,dets,fast=False,hand_tiles=H13)
dump(mem,'stale hint with uncertain chain -> reanchor?')
