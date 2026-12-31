from mahjong.table_memory import TableMemory
from mahjong.tiles import BASIC_TILE_NAMES
KW = dict(lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True, quality_weighting=True,
          live_turn_recovery=True, turn_recover_streak=2, occlude_after=4, live_meld_turn=True,
          live_ambiguity_pass=True, live_flag_release_hits=3, origin_strong_conf=0.80,
          origin_weak_mode=True, live_recovery_require_anchor=True, live_rotation_counting=True,
          live_tracking=True, assoc_margin=0.20, row_box_mode='current', ownership=True)
B0=[300.,300.,380.,350.]; B1=[420.,300.,500.,350.]; B2=[540.,300.,620.,350.]
H13=['1万']*13
def det(box,tile,conf=.95,did='d'):
    return {'box':list(box),'tile':tile,'conf':conf,'det_conf':conf,'cls_tile':tile,'cls_conf':conf,'det_tile':tile,'cls_skipped':False,'det_id':did,'zone':''}
def mk():
    return TableMemory({str(t):4 for t in BASIC_TILE_NAMES}, turn_order=('我','下家','对家','上家'), start_player='我', **KW)

print('=== hint set when memory has no more frames? check _hint_active boundary equality & negative ===')
mem=mk()
mem._hand_hint=('1万', 44.0)
for tt in (38.9, 39.0, 43.0, 44.0, 48.9, 49.0, 49.1):
    print(f' t={tt}: active={mem._hint_active(tt)}')

print('=== stale hint in memory after reset via _reset() direct (jumped path) ===')
mem=mk()
for i in range(4):
    mem.update(40+i*0.5, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13)
mem.update(44.0, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13, hand_discard='1万')
print('hint before gap:', mem._hand_hint)
# big forward jump > reset_gap: memory.update triggers _reset internally
mem.update(80.0, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13)
print('hint after 36s jump:', mem._hand_hint, 'deal', mem._deal_t, 'last_t', mem._last_t)
# also with hand_discard on the jump frame:
mem.update(83.0, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13, hand_discard='2万')
print('hint on jump frame with discard:', mem._hand_hint)
mem.update(120.0, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13)
print('hint after 37s jump WITH discard fed on jump frame:', mem._hand_hint)
