from mahjong.table_memory import TableMemory
from mahjong.tiles import BASIC_TILE_NAMES
KW = dict(lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True, quality_weighting=True,
          live_turn_recovery=True, turn_recover_streak=2, occlude_after=4, live_meld_turn=True,
          live_ambiguity_pass=True, live_flag_release_hits=3, origin_strong_conf=0.80,
          origin_weak_mode=True, live_recovery_require_anchor=True, live_rotation_counting=True,
          live_tracking=True, assoc_margin=0.20, row_box_mode='current', ownership=True)
B0=[300.,300.,380.,350.]; B1=[420.,300.,500.,350.]; B2=[540.,300.,620.,350.]; B3=[660.,300.,740.,350.]
H13=['1万']*13
def det(box,tile,conf=.95,did='d',zone=''):
    d={'box':list(box),'tile':tile,'conf':conf,'det_conf':conf,'cls_tile':tile,'cls_conf':conf,'det_tile':tile,'cls_skipped':False,'det_id':did}
    if zone: d['zone']=zone
    return d
def mk():
    return TableMemory({str(t):4 for t in BASIC_TILE_NAMES}, turn_order=('我','下家','对家','上家'), start_player='我', **KW)
def dump(mem, tag):
    print(tag, 'hint=', mem._hand_hint, 'next=', mem._next_turn)
    for tr in sorted(mem._tracks.values(), key=lambda x:x.track_id):
        print('  tr', tr.track_id, tr.label, 'zone=',tr.zone,'src=',tr.zone_source,'ev_hand=',tr.ev_hand,'confirmed=',tr.confirmed,'decided=',tr.decided,'unc=',tr.zone_uncertain,'collision=',tr.collision,'pending=',tr.pending_association)

print('=== Scenario E: two consecutive discards (item 11) ===')
mem=mk()
for i in range(4):
    mem.update(40+i*0.5, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13)
# I discard 1万, tile B1 appears, confirm
mem.update(44.0, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1')], fast=False, hand_tiles=H13, hand_discard='1万')
mem.update(44.5, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1')], fast=False, hand_tiles=H13)
dump(mem,'after my discard')
# Next: 下家 discard 2万 (B2), then immediately 对家 discard 3万 (B3)
mem.update(45.0, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1'), det(B2,'2万',did='d2')], fast=False, hand_tiles=H13)
mem.update(45.5, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1'), det(B2,'2万',did='d2')], fast=False, hand_tiles=H13)
mem.update(46.0, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1'), det(B2,'2万',did='d2'), det(B3,'3万',did='d3')], fast=False, hand_tiles=H13)
mem.update(46.5, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1'), det(B2,'2万',did='d2'), det(B3,'3万',did='d3')], fast=False, hand_tiles=H13)
dump(mem,'after 下家 2万, 对家 3万')

print('=== Scenario F: hint arrives while a flip track is still tentative (new tile not confirmed) ===')
mem=mk()
for i in range(4):
    mem.update(40+i*0.5, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13)
# t44: discard hint + new tile B1 (first frame tentative). B1 confirmed at t44.5; hint should be consumed at 44.5.
# But make B1 collide instead:
mem.update(44.0, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1')], fast=False, hand_tiles=H13, hand_discard='1万')
dump(mem,'t44 flip first frame')
mem.update(44.5, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1')], fast=False, hand_tiles=H13)
dump(mem,'t44.5 flip confirmed')
