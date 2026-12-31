from mahjong.table_memory import TableMemory
from mahjong.tiles import BASIC_TILE_NAMES
KW = dict(lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True, quality_weighting=True,
          live_turn_recovery=True, turn_recover_streak=2, occlude_after=4, live_meld_turn=True,
          live_ambiguity_pass=True, live_flag_release_hits=3, origin_strong_conf=0.80,
          origin_weak_mode=True, live_recovery_require_anchor=True, live_rotation_counting=True,
          live_tracking=True, assoc_margin=0.20, row_box_mode='current', ownership=True)
B0=[300.,300.,380.,350.]; B1=[420.,300.,500.,350.]; B2=[540.,300.,620.,350.]; B3=[660.,300.,740.,350.]
H13=['1万']*13
def det(box,tile,conf=.95,did='d'):
    return {'box':list(box),'tile':tile,'conf':conf,'det_conf':conf,'cls_tile':tile,'cls_conf':conf,'det_tile':tile,'cls_skipped':False,'det_id':did,'zone':'我'}
def mk():
    return TableMemory({str(t):4 for t in BASIC_TILE_NAMES}, turn_order=('我','下家','对家','上家'), start_player='我', **KW)

print("=== Scenario A: pre-deal tiles then first hand frame with discard ===")
mem=mk()
for i in range(4):
    mem.update(10+i*0.5, [det(B0,'西风',did='d0')], fast=False, hand_tiles=())
print('predeal traces:', [(tr.track_id,tr.label,tr.zone,tr.zone_source,tr.ev_hand,tr.predeal,tr.decided,tr.confirmed) for tr in mem._tracks.values()])
# first hand frame + discard + new tile
mem.update(12.0, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1')], fast=False, hand_tiles=H13, hand_discard='1万')
print('after t12: hint', mem._hand_hint, 'deal', mem._deal_t)
print([(tr.track_id,tr.label,tr.zone,tr.zone_source,tr.ev_hand,tr.predeal,tr.decided,tr.confirmed,round(tr.first_t,2)) for tr in mem._tracks.values()])
for k in range(2):
    mem.update(12.5+k*0.5, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1')], fast=False, hand_tiles=H13)
print('later: hint', mem._hand_hint, 'next', mem._next_turn)
print([(tr.track_id,tr.label,tr.zone,tr.zone_source,tr.ev_hand,tr.predeal,tr.decided,tr.confirmed) for tr in mem._tracks.values()])

print("=== Scenario A2: predeal older than sticky (chips) + first hand frame w/ discard ===")
mem=mk()
for i in range(16):
    mem.update(10+i*0.5, [det(B0,'西风',did='d0')], fast=False, hand_tiles=())
print('old tokens:', [(tr.track_id,tr.label,tr.zone,tr.zone_source,tr.decided,tr.confirmed) for tr in mem._tracks.values()])
mem.update(18.0, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1')], fast=False, hand_tiles=H13, hand_discard='1万')
print('after t18 hint', mem._hand_hint)
print([(tr.track_id,tr.label,tr.zone,tr.zone_source,tr.ev_hand,tr.predeal,tr.decided,tr.confirmed) for tr in mem._tracks.values()])
