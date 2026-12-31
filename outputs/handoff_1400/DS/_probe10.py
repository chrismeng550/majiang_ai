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
    print(tag, 'hint=', mem._hand_hint, 'next=', mem._next_turn, 'certain=', mem._turn_certain)
    for tr in sorted(mem._tracks.values(), key=lambda x:x.track_id):
        print('  tr', tr.track_id, tr.label, 'zone=',tr.zone,'src=',tr.zone_source,'ev_hand=',tr.ev_hand,'confirmed=',tr.confirmed,'decided=',tr.decided,'unc=',tr.zone_uncertain,'confirm_t=',tr.confirm_t)

print('=== Probe A: old undecided track claimed by later hint via reattribution (negative time, replay does not clear hint) ===')
mem=mk()
for i in range(4):
    mem.update(40+i*0.5, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13)
dump(mem, 'seed: 西风 decided?')
# prepare an undecided older track: B1 appears while B0 missing -> _advance_turn break (claim_grace)
mem.update(43.0, [det(B1,'2万',did='d1')], fast=False, hand_tiles=H13)   # B0 misses=1
mem.update(43.5, [det(B1,'2万',did='d1')], fast=False, hand_tiles=H13)   # B0 misses=2 -> missing; B1 confirmed; break
dump(mem, 't43.5 B1 confirmed but undecided (prev missing/claim_grace)')
# Now at 44.0 I discard 1万 -> hint; my tile not detected; B1 still undecided
mem.update(44.0, [det(B1,'2万',did='d1')], fast=False, hand_tiles=H13, hand_discard='1万')
dump(mem, 't44 hint set, B1 still undecided')
# Trigger automatic reattribution via public-ish path: simulate _resolve_live_flags? Use user confirm? Use _reattribute(user=False) directly
mem._reattribute(user=False)
dump(mem, 'after _reattribute(user=False)')
print('hint still set?', mem._hand_hint)

print('=== Probe B: turn_certain true + expected != 我 attacks hand hint (lost anchor) ===')
mem=mk()
for i in range(4):
    mem.update(40+i*0.5, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13)
mem._turn_certain=True; mem._next_turn='下家'; mem._last_player='我'
mem.update(44.0, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1')], fast=False, hand_tiles=H13, hand_discard='1万')
mem.update(44.5, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1')], fast=False, hand_tiles=H13)
dump(mem, 'turn_certain misleading -> my discard got assigned to')

print('=== Probe C: two consecutive discards overwrite hint ===')
mem=mk()
for i in range(4):
    mem.update(40+i*0.5, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13)
mem.update(44.0, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1')], fast=False, hand_tiles=H13, hand_discard='1万')
print('t44 hint', mem._hand_hint)
mem.update(44.5, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1'), det(B2,'2万',did='d2')], fast=False, hand_tiles=H13, hand_discard='2万')
mem.update(45.0, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1'), det(B2,'2万',did='d2')], fast=False, hand_tiles=H13)
dump(mem, 'after two discards')
