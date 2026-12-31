from mahjong.table_memory import TableMemory
from mahjong.tiles import BASIC_TILE_NAMES
KW = dict(lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True, quality_weighting=True,
          live_turn_recovery=True, turn_recover_streak=2, occlude_after=4, live_meld_turn=True,
          live_ambiguity_pass=True, live_flag_release_hits=3, origin_strong_conf=0.80,
          origin_weak_mode=True, live_recovery_require_anchor=True, live_rotation_counting=True,
          live_tracking=True, assoc_margin=0.20, row_box_mode='current', ownership=True)
B0=[300.,300.,380.,350.]; BF=[900.,600.,980.,650.]; BF2=[1100.,600.,1180.,650.]
H13=['1万']*13
def det(box,tile,conf=.95,did='d'):
    return {'box':list(box),'tile':tile,'conf':conf,'det_conf':conf,'cls_tile':tile,'cls_conf':conf,'det_tile':tile,'cls_skipped':False,'det_id':did,'zone':''}
def mk():
    return TableMemory({str(t):4 for t in BASIC_TILE_NAMES}, turn_order=('我','下家','对家','上家'), start_player='我', **KW)
def dump(mem, tag):
    print(tag, 'hint=', mem._hand_hint, 'next=', mem._next_turn, 'certain=', mem._turn_certain, 'frames=', mem._frames)
    for tr in sorted(mem._tracks.values(), key=lambda x:x.track_id):
        print('  tr', tr.track_id, tr.label, 'zone=',tr.zone,'src=',tr.zone_source,'ev_hand=',tr.ev_hand,'confirmed=',tr.confirmed,'decided=',tr.decided,'unc=',tr.zone_uncertain,'confirm_frame=',tr.confirm_frame,'confirm_t=',tr.confirm_t,'first=',round(tr.first_t,2),'misses=',tr.misses)

print('=== Natural repro: claim_grace defers an older confirmed tile; later hint retro-claims it (negative dt) ===')
mem=mk()
for i in range(4):
    mem.update(40+i*0.5, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13)
dump(mem, 'seed')
# 43.0: B0 missing (misses=1), new far tile BF 2万 appears
mem.update(43.0, [det(BF,'2万',did='d1')], fast=False, hand_tiles=H13)
mem.update(43.5, [det(BF,'2万',did='d1')], fast=False, hand_tiles=H13)   # B0 misses=2 -> missing; BF confirmed (hits=2) but _advance_turn breaks
dump(mem, 't43.5 BF confirmed undecided (prev missing)')
# 44.0: hint arrives (I discard 1万, my tile missed at far box BF2? no tile) -> BF still deferred?
mem.update(44.0, [det(BF,'2万',did='d1')], fast=False, hand_tiles=H13, hand_discard='1万')
dump(mem, 't44.0 hint set while BF deferred')
mem.update(44.5, [det(BF,'2万',did='d1')], fast=False, hand_tiles=H13)
dump(mem, 't44.5 after grace ends')
