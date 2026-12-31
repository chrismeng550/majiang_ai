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
def det(box,tile,conf=.95,did='d',zone=''):
    d={'box':list(box),'tile':tile,'conf':conf,'det_conf':conf,'cls_tile':tile,'cls_conf':conf,'det_tile':tile,'cls_skipped':False,'det_id':did}
    if zone: d['zone']=zone
    return d
def mk():
    return TableMemory({str(t):4 for t in BASIC_TILE_NAMES}, turn_order=('我','下家','对家','上家'), start_player='我', **KW)

print('=== 12b: flag consensus new=1 old=0 vs old=1 new=0 vs both ===')
for new, old in (('0','0'),('1','0'),('0','1'),('1','1'),('true','off'),('yes','0'),('on','false')):
    os.environ.pop('MAHJONG_HAND_LABEL_HINT', None); os.environ.pop('MAHJONG_HAND_DISCARD_LABEL_HINT', None)
    os.environ['MAHJONG_HAND_LABEL_HINT']=new; os.environ['MAHJONG_HAND_DISCARD_LABEL_HINT']=old
    mem=mk()
    en=mem._hand_label_hint_enabled
    # also test with whitespace/case variations
    print(f'new={new!r} old={old!r} -> enabled={en}')
os.environ.pop('MAHJONG_HAND_LABEL_HINT', None); os.environ.pop('MAHJONG_HAND_DISCARD_LABEL_HINT', None)
# whitespace: env_flag_truthy strips; live_server _env_flag vs truthy differences: truthy only ("1","true","on","yes"), flag env_flag accepts other tokens (e.g. "2" -> true via env_flag but truthy False)
for val in ('1','true','TRUE',' on ','yes','0','false','off','no','','2','enable'):
    os.environ['MAHJONG_HAND_LABEL_HINT']=val
    mem=mk()
    print(f'val={val!r} -> truthy={mem._hand_label_hint_enabled}')
os.environ.pop('MAHJONG_HAND_LABEL_HINT', None)
