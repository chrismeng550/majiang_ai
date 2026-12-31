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
    print(tag, 'hint=', mem._hand_hint, 'next=', mem._next_turn, 'certain=', mem._turn_certain, 'last=', mem._last_player)
    for tr in sorted(mem._tracks.values(), key=lambda x:x.track_id):
        print('  tr', tr.track_id, tr.label, 'zone=',tr.zone,'src=',tr.zone_source,'ev_hand=',tr.ev_hand,'confirmed=',tr.confirmed,'decided=',tr.decided,'unc=',tr.zone_uncertain,'owner_locked=',tr.owner_locked)

print('=== Item 7 clean: meld override 下家 consumes next tile (my discard arrives same window) ===')
mem=mk()
for i in range(4):
    mem.update(40+i*0.5, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13)
# Real-ish: first tile decided uncertain; anchor via hand at 44? Let's give hand anchor first to 我 at 44 -> next 下家. Then simulate 下家 meld override, then my tile with hint.
mem.update(44.0,[det(B0,'西风',did='d0'),det(B1,'1万',did='d1')],fast=False,hand_tiles=H13,hand_discard='1万')
mem.update(44.5,[det(B0,'西风',did='d0'),det(B1,'1万',did='d1')],fast=False,hand_tiles=H13)
dump(mem,'after hand anchor 我')
mem.update(45.0,[det(B0,'西风',did='d0'),det(B1,'1万',did='d1'),det(B2,'2万',did='d2')],fast=False,hand_tiles=H13)
mem.update(45.5,[det(B0,'西风',did='d0'),det(B1,'1万',did='d1'),det(B2,'2万',did='d2')],fast=False,hand_tiles=H13)
dump(mem,'after 下家 tile 2万')
# meld override 对家 just happened at 45.6 (set via _set_meld_override after last_t 45.5)
mem._set_meld_override('对家'); mem._last_t=45.5 if mem._last_t is None else mem._last_t
# now at 46.0 my discard 3万 appears as new tile B3 with hint
mem.update(46.0,[det(B0,'西风',did='d0'),det(B1,'1万',did='d1'),det(B2,'2万',did='d2'),det(B3,'3万',did='d3')],fast=False,hand_tiles=H13,hand_discard='3万')
dump(mem,'t46 hint + new tile B3 with override 对家')
for k in range(2):
    mem.update(46.5+k*0.5,[det(B0,'西风',did='d0'),det(B1,'1万',did='d1'),det(B2,'2万',did='d2'),det(B3,'3万',did='d3')],fast=False,hand_tiles=H13)
dump(mem,'after B3 confirmed (override should force 对家?)')
