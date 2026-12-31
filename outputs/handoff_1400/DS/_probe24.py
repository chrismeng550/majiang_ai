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
        print('  tr', tr.track_id, tr.label, 'zone=',tr.zone,'src=',tr.zone_source,'ev_hand=',tr.ev_hand,'decided=',tr.decided,'confirmed=',tr.confirmed,'confirm_t=',tr.confirm_t)

print('=== replay multi-claim: two undecided confirmed tiles before hint, then re-attribute ===')
mem=mk()
# seed a decided anchor? give hand at 40
for i in range(4):
    mem.update(40+i*0.5, [det(bx(0),'西风',did='d0')], fast=False, hand_tiles=H13)
mem.update(41.0,[det(bx(0),'西风',did='d0'),det(bx(1),'1万',did='d1')],fast=False,hand_tiles=H13,hand_discard='1万')
mem.update(41.5,[det(bx(0),'西风',did='d0'),det(bx(1),'1万',did='d1')],fast=False,hand_tiles=H13)
dump(mem,'anchor')
# make two tiles confirmed but undecided: remove previous (bx1) so claim_grace defers; new bx2 and bx3
dets=[det(bx(0),'西风',did='d0')]
# bx1 disappears, bx2 appears 42.0
dets2=[det(bx(0),'西风',did='d0'), det(bx(2),'2万',did='d2')]
for k,t in enumerate((42.0,42.5)):
    mem.update(t,dets2,fast=False,hand_tiles=H13)
dump(mem,'after bx2 confirmed (prev bx1 missing -> deferred)')
# 43.0: another new bx3 3万 appears while bx2 undecided
dets3=dets2+[det(bx(3),'3万',did='d3')]
for k,t in enumerate((43.0,43.5,44.0,44.5,45.0)):
    mem.update(t,dets3,fast=False,hand_tiles=H13)
dump(mem,'after several frames (should have got decided by grace end)')
