from mahjong.table_memory import TableMemory
from mahjong.tiles import BASIC_TILE_NAMES
KW = dict(lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True, quality_weighting=True,
          live_turn_recovery=True, turn_recover_streak=2, occlude_after=4, live_meld_turn=True,
          live_ambiguity_pass=True, live_flag_release_hits=3, origin_strong_conf=0.80,
          origin_weak_mode=True, live_recovery_require_anchor=True, live_rotation_counting=True,
          live_tracking=True, assoc_margin=0.20, row_box_mode='current', ownership=True)
B0=[300.,300.,380.,350.]; B1=[420.,300.,500.,350.]; B2=[540.,300.,620.,350.]; B3=[660.,300.,740.,350.]; B4=[780.,300.,860.,350.]
H13=['1万']*13
def det(box,tile,conf=.95,did='d'):
    return {'box':list(box),'tile':tile,'conf':conf,'det_conf':conf,'cls_tile':tile,'cls_conf':conf,'det_tile':tile,'cls_skipped':False,'det_id':did,'zone':''}
def mk():
    return TableMemory({str(t):4 for t in BASIC_TILE_NAMES}, turn_order=('我','下家','对家','上家'), start_player='我', **KW)
def dump(mem, tag):
    print(tag, 'hint=', mem._hand_hint, 'next=', mem._next_turn, 'certain=', mem._turn_certain, 'anchored=', mem._anchored, 'last=', mem._last_player)
    for tr in sorted(mem._tracks.values(), key=lambda x:x.track_id):
        print('  tr', tr.track_id, tr.label, 'zone=',tr.zone,'src=',tr.zone_source,'ev_hand=',tr.ev_hand,'confirmed=',tr.confirmed,'decided=',tr.decided,'unc=',tr.zone_uncertain,'confirm_t=',tr.confirm_t,'first=',round(tr.first_t,2))

print('=== hint never expires/clears if no tile consumes it ===')
mem=mk()
for i in range(4):
    mem.update(40+i*0.5, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13)
mem.update(44.0, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13, hand_discard='1万')
print('t44 hint:', mem._hand_hint)
for i in range(1, 20):
    mem.update(44.0+i*3.0, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13)
print('t+57s hint:', mem._hand_hint, 'active at current t?', mem._hint_active(44.0+57.0))

print('=== reattribution replay with active hint: multiple undecided claim? ===')
mem=mk()
# construct two confirmed-but-undecided tracks via missing prev (claim_grace) at 43.0, 43.5?
# easier: seed track, make prev missing, let new tracks confirm and stay undecided due to grace
for i in range(4):
    mem.update(40+i*0.5, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13)
# 43.0: B1 (2万) with B0 missing -> B0 misses=1; B1 tentative
mem.update(43.0, [det(B1,'2万',did='d1')], fast=False, hand_tiles=H13)
# 43.5: B1 confirmed; B0 misses=2 missing -> advance breaks (prev missing, grace)
mem.update(43.5, [det(B1,'2万',did='d1')], fast=False, hand_tiles=H13)
dump(mem,'t43.5 B1 confirmed undecided')
# 44.0: my real discard 1万 appears at B2 with hint; B1 still deferred; B2 tentative
mem.update(44.0, [det(B1,'2万',did='d1'), det(B2,'1万',did='d2')], fast=False, hand_tiles=H13, hand_discard='1万')
dump(mem,'t44.0 hint + B2 new')
# 44.5: trigger reattribute via manual flag? first let normal flow: B2 confirms at 44.5 -> _advance_turn decides B1 first (grace over) with hint
mem.update(44.5, [det(B1,'2万',did='d1'), det(B2,'1万',did='d2')], fast=False, hand_tiles=H13)
dump(mem,'t44.5 after B1 due')
