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

print('=== scenario: hand anchor, then opponent tile undecided via missing prev; hint arrives next frame BEFORE decision? ===')
mem=mk()
for i in range(4):
    mem.update(40+i*0.5, [det(bx(0),'西风',did='d0')], fast=False, hand_tiles=H13)
mem.update(42.0,[det(bx(0),'西风',did='d0'),det(bx(1),'1万',did='d1')],fast=False,hand_tiles=H13,hand_discard='1万')
mem.update(42.5,[det(bx(0),'西风',did='d0'),det(bx(1),'1万',did='d1')],fast=False,hand_tiles=H13)
dump(mem,'anchor 我 next 下家')
# 43.0: 下家 tile 2万 appears; prev (1万) missing -> deferred
mem.update(43.0,[det(bx(0),'西风',did='d0'),det(bx(2),'2万',did='d2')],fast=False,hand_tiles=H13)
mem.update(43.5,[det(bx(0),'西风',did='d0'),det(bx(2),'2万',did='d2')],fast=False,hand_tiles=H13)
dump(mem,'43.5 2万 deferred (prev 1万 missing)')
# 44.0: hint (my actual discard 3万 at 44.0, but tile missed) while 2万 still deferred? at 44.0 grace ends (frames 43.5=frame?, let's see)
mem.update(44.0,[det(bx(0),'西风',did='d0'),det(bx(2),'2万',did='d2')],fast=False,hand_tiles=H13,hand_discard='3万')
dump(mem,'44.0 hint set')
mem.update(44.5,[det(bx(0),'西风',did='d0'),det(bx(2),'2万',did='d2')],fast=False,hand_tiles=H13)
dump(mem,'44.5')
