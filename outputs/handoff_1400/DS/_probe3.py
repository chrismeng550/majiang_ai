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
def dump(mem, tag):
    print(tag, 'hint=', mem._hand_hint, 'next=', mem._next_turn)
    for tr in sorted(mem._tracks.values(), key=lambda x:x.track_id):
        print('  tr', tr.track_id, tr.label, 'zone=',tr.zone,'src=',tr.zone_source,'ev_hand=',tr.ev_hand,'confirmed=',tr.confirmed,'decided=',tr.decided,'misses=',tr.misses,'state=',tr.state,'first=',tr.first_t)

print('=== Scenario B: base anchor misses, new tile appears with discard, break waiting ===')
mem=mk()
for i in range(4):
    mem.update(40+i*0.5, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13)
dump(mem, 'seed')
# B0 disappears, B1 appears (new tile), hand discard hint given at same frame
mem.update(44.0, [det(B1,'1万',did='d1')], fast=False, hand_tiles=H13, hand_discard='1万')
dump(mem,'t44 (B0 missing, B1 new, hint)')
mem.update(44.5, [det(B1,'1万',did='d1')], fast=False, hand_tiles=H13)
dump(mem,'t44.5 (B0 missing, B1 repeat)')
mem.update(45.0, [det(B1,'1万',did='d1')], fast=False, hand_tiles=H13)
dump(mem,'t45 (still missing B0)')
mem.update(45.5, [det(B1,'1万',did='d1'), det(B2,'2万',did='d2')], fast=False, hand_tiles=H13)
dump(mem,'t45.5 B2 appears')
for k in range(3):
    mem.update(46.0+k*0.5, [det(B1,'1万',did='d1'), det(B2,'2万',did='d2')], fast=False, hand_tiles=H13)
dump(mem,'t47.5')
