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
    return {'box':list(box),'tile':tile,'conf':conf,'det_conf':conf,'cls_tile':tile,'cls_conf':conf,'det_tile':tile,'cls_skipped':False,'det_id':did,'zone':''}
def mk():
    return TableMemory({str(t):4 for t in BASIC_TILE_NAMES}, turn_order=('我','下家','对家','上家'), start_player='我', **KW)
def dump(mem, tag):
    print(tag, 'hint=', mem._hand_hint, 'next=', mem._next_turn, 'certain=', mem._turn_certain, 'anchored=', mem._anchored)
    for tr in sorted(mem._tracks.values(), key=lambda x:x.track_id):
        print('  tr', tr.track_id, tr.label, 'zone=',tr.zone,'src=',tr.zone_source,'ev_hand=',tr.ev_hand,'confirmed=',tr.confirmed,'decided=',tr.decided,'unc=',tr.zone_uncertain,'conf=',tr.zone_conf)

print('=== item 10: after turn_recovered chain established, hand hint re-anchors ===')
mem=mk()
# 1) hand anchor 我 at t=40, so _anchored True, next 下家, certain
for i in range(4):
    mem.update(40+i*0.5, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13)
mem.update(42.0, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1')], fast=False, hand_tiles=H13, hand_discard='1万')
mem.update(42.5, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1')], fast=False, hand_tiles=H13)
dump(mem,'hand anchor 我')
# 2) 下家 discards 2万, then 对家 discards 3万, then 上家 discards 4万 (all turn)
mem.update(43.0, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1'), det(B2,'2万',did='d2')], fast=False, hand_tiles=H13)
mem.update(43.5, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1'), det(B2,'2万',did='d2')], fast=False, hand_tiles=H13)
dump(mem,'下家 2万')
# verify turn chain then give hint out of turn? e.g. 对家 discards; my tile appears w/ hint when turn is 对家
mem.update(44.0, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1'), det(B2,'2万',did='d2'), det(B3,'3万',did='d3')], fast=False, hand_tiles=H13, hand_discard='9万')
mem.update(44.5, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1'), det(B2,'2万',did='d2'), det(B3,'3万',did='d3')], fast=False, hand_tiles=H13)
dump(mem,'对家 3万 + stale hint 9万')
