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

print('=== Probe: _hint_active negative time (past confirm_t) ===')
mem=mk()
mem._hand_hint=('1万', 44.0)
print('t=40 ->', mem._hint_active(40.0), ' t=50 ->', mem._hint_active(50.0), ' t=49 ->', mem._hint_active(49.0))

print('=== Probe: hint persists then reattribute hijacks older undecided track ===')
mem=mk()
for i in range(4):
    mem.update(40+i*0.5, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13)
# new tile B1 appears alone with no hand evidence -> uncertain/undecided first frames
for i in range(2):
    mem.update(44.0+i*0.5, [det(B0,'西风',did='d0'), det(B1,'2万',did='d1')], fast=False, hand_tiles=H13)
print('before hint:', [(tr.track_id,tr.label,tr.zone,tr.zone_source,tr.confirmed,tr.decided) for tr in mem._tracks.values()])
# discard hint set at 45.0 but no new confirmed tile this frame (B1 already confirmed? check)
mem.update(45.0, [det(B0,'西风',did='d0'), det(B1,'2万',did='d1')], fast=False, hand_tiles=H13, hand_discard='1万')
print('after hint frame: hint=', mem._hand_hint)
# trigger a re-attribute like user fix / flag release would
mem._need_reattribute = True
mem.update(45.5, [det(B0,'西风',did='d0'), det(B1,'2万',did='d1')], fast=False, hand_tiles=H13)
print('after reattr:', [(tr.track_id,tr.label,tr.zone,tr.zone_source,tr.ev_hand,tr.decided) for tr in mem._tracks.values()])
print('hint after reattr:', mem._hand_hint, 'next', mem._next_turn)
