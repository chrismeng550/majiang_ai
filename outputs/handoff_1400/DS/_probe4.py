from mahjong.table_memory import TableMemory
from mahjong.tiles import BASIC_TILE_NAMES
KW = dict(lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True, quality_weighting=True,
          live_turn_recovery=True, turn_recover_streak=2, occlude_after=4, live_meld_turn=True,
          live_ambiguity_pass=True, live_flag_release_hits=3, origin_strong_conf=0.80,
          origin_weak_mode=True, live_recovery_require_anchor=True, live_rotation_counting=True,
          live_tracking=True, assoc_margin=0.20, row_box_mode='current', ownership=True)
B0=[300.,300.,380.,350.]; B1=[420.,300.,500.,350.]; B2=[540.,300.,620.,350.]; B3=[660.,300.,740.,350.]; B4=[180.,300.,260.,350.]
H13=['1万']*13
def det(box,tile,conf=.95,did='d'):
    return {'box':list(box),'tile':tile,'conf':conf,'det_conf':conf,'cls_tile':tile,'cls_conf':conf,'det_tile':tile,'cls_skipped':False,'det_id':did,'zone':'我'}
def mk():
    return TableMemory({str(t):4 for t in BASIC_TILE_NAMES}, turn_order=('我','下家','对家','上家'), start_player='我', **KW)
def dump(mem, tag):
    print(tag, 'hint=', mem._hand_hint, 'next=', mem._next_turn, 'certain=', mem._turn_certain)
    for tr in sorted(mem._tracks.values(), key=lambda x:x.track_id):
        print('  tr', tr.track_id, tr.label, 'zone=',tr.zone,'src=',tr.zone_source,'ev_hand=',tr.ev_hand,'ev_claim=',tr.ev_claim,'ev_origin=',tr.ev_origin,'confirmed=',tr.confirmed,'decided=',tr.decided,'unc=',tr.zone_uncertain,'meld_id=',tr.meld_id)

print('=== Scenario C (item 3): discard hint but discarded tile never appears; next player tile consumes hint ===')
mem=mk()
for i in range(4):
    mem.update(40+i*0.5, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13)
# t44: I discard 1万, but tile missed in detection; no new tile
mem.update(44.0, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13, hand_discard='1万')
dump(mem,'t44 hint set, no new tile')
# t45: next player (下家) discards 2万 -> new tile appears
mem.update(45.0, [det(B0,'西风',did='d0'), det(B1,'2万',did='d1')], fast=False, hand_tiles=H13, hand_discard=None)
mem.update(45.5, [det(B0,'西风',did='d0'), det(B1,'2万',did='d1')], fast=False, hand_tiles=H13)
dump(mem,'t45.5 下家 real discard consumed hint?')
for k in range(2):
    mem.update(46.0+k*0.5, [det(B0,'西风',did='d0'), det(B1,'2万',did='d1'), det(B2,'3万',did='d2')], fast=False, hand_tiles=H13)
dump(mem,'t47')

print('=== Scenario D (item 7): meld override + discard same frame ===')
mem=mk()
# Need a meld for 下家, then my discard in same frame? Simulate: set meld override 下家 via detected meld, then new tile with hand hint
for i in range(4):
    mem.update(40+i*0.5, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13)
# mimic freshly confirmed meld by directly setting override (same as _set_meld_override)
mem._set_meld_override('下家')
mem._last_player='下家'
dump(mem,'after meld override 下家')
mem.update(44.0, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1')], fast=False, hand_tiles=H13, hand_discard='1万')
dump(mem,'t44 my discard w/ hint while override 下家')
mem.update(44.5, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1')], fast=False, hand_tiles=H13)
dump(mem,'t44.5')
mem.update(45.0, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1'), det(B2,'2万',did='d2')], fast=False, hand_tiles=H13)
mem.update(45.5, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1'), det(B2,'2万',did='d2')], fast=False, hand_tiles=H13)
dump(mem,'t45.5 next tile')
