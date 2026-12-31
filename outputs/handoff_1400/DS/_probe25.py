from mahjong.table_memory import TableMemory
from mahjong.tiles import BASIC_TILE_NAMES
KW = dict(lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True, quality_weighting=True,
          live_turn_recovery=True, turn_recover_streak=2, occlude_after=4, live_meld_turn=True,
          live_ambiguity_pass=True, live_flag_release_hits=3, origin_strong_conf=0.80,
          origin_weak_mode=True, live_recovery_require_anchor=True, live_rotation_counting=True,
          live_tracking=True, assoc_margin=0.20, row_box_mode='current', ownership=True)
def bx(i): return [300.+140*i, 300., 380.+140*i, 350.]
H13=['1万']*13
def det(box,tile,conf=.95,did='d'):
    return {'box':list(box),'tile':tile,'conf':conf,'det_conf':conf,'cls_tile':tile,'cls_conf':conf,'det_tile':tile,'cls_skipped':False,'det_id':did,'zone':''}
def mk():
    return TableMemory({str(t):4 for t in BASIC_TILE_NAMES}, turn_order=('我','下家','对家','上家'), start_player='我', **KW)
def dump(mem, tag):
    print(tag, 'hint=', mem._hand_hint, 'next=', mem._next_turn)
    for tr in sorted(mem._tracks.values(), key=lambda x:x.track_id):
        print('  tr', tr.track_id, tr.label, 'zone=',tr.zone,'src=',tr.zone_source,'ev_hand=',tr.ev_hand,'decided=',tr.decided,'confirmed=',tr.confirmed,'confirm_t=',tr.confirm_t,'first_t=',tr.first_t)

print('=== delayed reattribute (after 5s window) still reads stale hint via negative/old confirm_t ===')
mem=mk()
for i in range(4):
    mem.update(40+i*0.5, [det(bx(0),'西风',did='d0')], fast=False, hand_tiles=H13)
# 41.0-41.5: 下家 tile 2万 confirmed & decided? show it's decided. Need an undecided older tile: make it via claim_grace with missing prev
mem.update(42.0, [det(bx(1),'2万',did='d1')], fast=False, hand_tiles=H13)   # B0 miss1
mem.update(42.5, [det(bx(1),'2万',did='d1')], fast=False, hand_tiles=H13)   # B0 miss2 missing; B1 confirmed but deferred
dump(mem,'t42.5 deferred B1')
# 43.0 hint set (my discard 1万, undetected); B1 still deferred due to grace? frames...
mem.update(43.0, [det(bx(1),'2万',did='d1')], fast=False, hand_tiles=H13, hand_discard='1万')
dump(mem,'t43 hint set, B1 still deferred?')
# jump ahead 10s (no tiles) so hint ages out; B1 remains deferred? after grace passes at 43.0 it would decide. So force B1 never decided: it will be decided at next frame... check
for i in range(1,4):
    mem.update(43.0+i*3.0, [det(bx(1),'2万',did='d1')], fast=False, hand_tiles=H13)
dump(mem,'after 9s: B1 decided? hint stale? hint_active now?')
# now a fresh undecided track arrives at 60.0? B2 appears; with prev still present
mem.update(60.0, [det(bx(1),'2万',did='d1'), det(bx(2),'3万',did='d2')], fast=False, hand_tiles=H13)
mem.update(60.5, [det(bx(1),'2万',did='d1'), det(bx(2),'3万',did='d2')], fast=False, hand_tiles=H13)
dump(mem,'t60.5 B2 confirmed (stale hint still in memory)')
print('hint_active(60.5)=', mem._hint_active(60.5), 'hint=', mem._hand_hint)
