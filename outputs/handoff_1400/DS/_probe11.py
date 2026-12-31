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
    print(tag, 'hint=', mem._hand_hint, 'next=', mem._next_turn, 'certain=', mem._turn_certain, 'frames=', mem._frames)
    for tr in sorted(mem._tracks.values(), key=lambda x:x.track_id):
        print('  tr', tr.track_id, tr.label, 'zone=',tr.zone,'src=',tr.zone_source,'ev_hand=',tr.ev_hand,'confirmed=',tr.confirmed,'decided=',tr.decided,'unc=',tr.zone_uncertain,'confirm_frame=',tr.confirm_frame,'confirm_t=',tr.confirm_t,'first=',round(tr.first_t,2))

print('=== Natural repro: claim_grace defers an older confirmed tile until after my discard hint ===')
mem=mk()
for i in range(4):
    mem.update(40+i*0.5, [det(B0,'西风',did='d0')], fast=False, hand_tiles=H13)
dump(mem, 'seed')
mem.update(42.0, [det(B1,'2万',did='d1')], fast=False, hand_tiles=H13)   # B0 missing; B1 new tentative
mem.update(42.5, [det(B1,'2万',did='d1')], fast=False, hand_tiles=H13)   # B0 missing 2; B1 confirmed
dump(mem, 't42.5')
mem.update(43.0, [det(B1,'2万',did='d1')], fast=False, hand_tiles=H13)
dump(mem, 't43.0')
# t43.5: I discard 1万; tile B2 appears (new); hint set. B1 becomes due (frames-confirm_frame >=2)
mem.update(43.5, [det(B1,'2万',did='d1'), det(B2,'1万',did='d2')], fast=False, hand_tiles=H13, hand_discard='1万')
dump(mem, 't43.5 my discard + hint')
for k in range(2):
    mem.update(44.0+k*0.5, [det(B1,'2万',did='d1'), det(B2,'1万',did='d2')], fast=False, hand_tiles=H13)
dump(mem, 'after confirm')
