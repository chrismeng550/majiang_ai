import os
from mahjong.table_memory import TableMemory
from mahjong.tiles import BASIC_TILE_NAMES
KW = dict(lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True, quality_weighting=True,
          live_turn_recovery=True, turn_recover_streak=2, occlude_after=4, live_meld_turn=True,
          live_ambiguity_pass=True, live_flag_release_hits=3, origin_strong_conf=0.80,
          origin_weak_mode=True, live_recovery_require_anchor=True, live_rotation_counting=True,
          live_tracking=True, assoc_margin=0.20, row_box_mode='current', ownership=True)
B0=[300.,300.,380.,350.]; B1=[420.,300.,500.,350.]; B2=[540.,300.,620.,350.]
H13=['1万']*13
def det(box,tile,conf=.95,did='d'):
    return {'box':list(box),'tile':tile,'conf':conf,'det_conf':conf,'cls_tile':tile,'cls_conf':conf,'det_tile':tile,'cls_skipped':False,'det_id':did,'zone':'我'}
def mk():
    return TableMemory({str(t):4 for t in BASIC_TILE_NAMES}, turn_order=('我','下家','对家','上家'), start_player='我', **KW)

print('=== item 12 truth table: label backfill gating [new, old] ===')
for new in ('0','1'):
    for old in ('0','1'):
        os.environ.pop('MAHJONG_HAND_LABEL_HINT', None); os.environ.pop('MAHJONG_HAND_DISCARD_LABEL_HINT', None)
        if new is not None: os.environ['MAHJONG_HAND_LABEL_HINT']=new
        os.environ['MAHJONG_HAND_DISCARD_LABEL_HINT']=old
        mem=mk()
        en = mem._hand_label_hint_enabled
        for i in range(4):
            mem.update(40+i*0.5, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13)
        mem.update(44.0, [det(B0,'西风',did='d0'), det(B1,'',conf=0.0,did='d1')], fast=False, hand_tiles=H13, hand_discard='1万')
        mem.update(44.5, [det(B0,'西风',did='d0'), det(B1,'',conf=0.0,did='d1')], fast=False, hand_tiles=H13)
        tr1=[tr for tr in mem._tracks.values() if tr.first_t>=43.9][0]
        print(f'new={new} old={old} en={en} label={tr1.label} label_source={tr1.label_source} zone={tr1.zone}/{tr1.zone_source} ev_hand={tr1.ev_hand}')
os.environ.pop('MAHJONG_HAND_LABEL_HINT', None); os.environ.pop('MAHJONG_HAND_DISCARD_LABEL_HINT', None)

print('=== item 2 variant: hint at base anchor, but turn_certain already True (real discard with my tile while turn certain) ===')
mem=mk()
for i in range(4):
    mem.update(40+i*0.5, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13)
mem._next_turn='我'; mem._turn_certain=True; mem._last_player='上家'
mem.update(44.0, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1')], fast=False, hand_tiles=H13, hand_discard='1万')
mem.update(44.5, [det(B0,'西风',did='d0'), det(B1,'1万',did='d1')], fast=False, hand_tiles=H13)
tr1=[tr for tr in mem._tracks.values() if tr.first_t>=43.9][0]
print('turn_certain=True at my discard: zone=',tr1.zone,'src=',tr1.zone_source,'ev_hand=',tr1.ev_hand,'hint=',mem._hand_hint,'next=',mem._next_turn)
