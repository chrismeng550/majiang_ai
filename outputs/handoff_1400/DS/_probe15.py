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
def dump(mem, tag):
    print(tag, 'hint=', mem._hand_hint, 'next=', mem._next_turn, 'certain=', mem._turn_certain, 'last=', mem._last_player)
    for tr in sorted(mem._tracks.values(), key=lambda x:x.track_id):
        print('  tr', tr.track_id, tr.label, 'zone=',tr.zone,'src=',tr.zone_source,'ev_hand=',tr.ev_hand,'confirmed=',tr.confirmed,'decided=',tr.decided,'unc=',tr.zone_uncertain,'first=',tr.first_t,'confirm_t=',tr.confirm_t)

print('=== leak from turn_certain mismatch -> later tile hijacked as my hand anchor ===')
mem=mk()
for i in range(4):
    mem.update(40+i*0.5, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13)
mem._turn_certain=True; mem._next_turn='下家'; mem._last_player='我'
mem.update(44.0, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1')], fast=False, hand_tiles=H13, hand_discard='1万')
mem.update(44.5, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1')], fast=False, hand_tiles=H13)
dump(mem,'after B1 confirmed (hint leaked)')
mem.update(45.0, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1'), det(B2,'2万',did='d2')], fast=False, hand_tiles=H13)
mem.update(45.5, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1'), det(B2,'2万',did='d2')], fast=False, hand_tiles=H13)
dump(mem,'after next tile B2 confirmed -> hijacked?')

print('=== item 11: two consecutive discards hint overwrite before first tile decided ===')
mem=mk()
for i in range(4):
    mem.update(40+i*0.5, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13)
# t44.0: first discard 1万, B1 first seen. t44.5: second discard 2万, B2 first seen; B1 becomes confirmed at 44.5 using overwritten hint
mem.update(44.0, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1')], fast=False, hand_tiles=H13, hand_discard='1万')
print('t44 hint', mem._hand_hint)
mem.update(44.5, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1'), det(B2,'2万',did='d2')], fast=False, hand_tiles=H13, hand_discard='2万')
mem.update(45.0, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1'), det(B2,'2万',did='d2')], fast=False, hand_tiles=H13)
dump(mem,'after two discards in 2 frames')
