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
        print('  tr', tr.track_id, tr.label, 'zone=',tr.zone,'src=',tr.zone_source,'ev_hand=',tr.ev_hand,'confirmed=',tr.confirmed,'decided=',tr.decided,'collision=',tr.collision,'pending=',tr.pending_association,'confirm_t=',tr.confirm_t,'first=',round(tr.first_t,2))

print('=== Natural collision release + reattribute with future hint (negative time window) ===')
mem=mk()
for i in range(4):
    mem.update(40+i*0.5, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13)
dump(mem,'seed')
# 下家 discards 2万 at 44.0, but displaced/jumping -> collision. Make B1 appear while B0... 
# Simulate: B1 appears at 44.0; at 44.5 B0 still; then at 45.0 new box B2 near B1 (within collision) causes collision?
# Try classic: two detections near same place -> pending_association
mem.update(44.0, [det(B0,'西风',did='d0'), det(B1,'2万',did='d1')], fast=False, hand_tiles=H13)
mem.update(44.5, [det(B0,'西风',did='d0'), det(B1,'2万',did='d1')], fast=False, hand_tiles=H13)
dump(mem,'after 下家 2万 confirmed')
# Now 对家's tile at 45.0 appears at position SPOT2; then at 45.5 I give hand_discard hint (my turn => 1万) while 对家 tile still tentative / blocked by claim_grace?
mem.update(45.0, [det(B0,'西风',did='d0'), det(B1,'2万',did='d1')], fast=False, hand_tiles=H13, hand_discard='1万')
dump(mem,'hint set at 45.0 (my turn) but my tile missed')
# At 45.5 对家 tile B2 appears (after my real discard missed). Should consume hint wrongly!
mem.update(45.5, [det(B0,'西风',did='d0'), det(B1,'2万',did='d1'), det(B2,'3万',did='d2')], fast=False, hand_tiles=H13)
mem.update(46.0, [det(B0,'西风',did='d0'), det(B1,'2万',did='d1'), det(B2,'3万',did='d2')], fast=False, hand_tiles=H13)
dump(mem,'after B2 confirmed (对家 3万?)')
