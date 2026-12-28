# -*- coding: utf-8 -*-
"""用户纠正与自我学习（纠正记忆 + 样本学习 + 动作标记）。

本文件现为纯门面（Facade），仅 re-export 拆分后的子模块符号；
实现位于 ``learning_core`` / ``learning_corrections`` / ``learning_marks`` /
``learning_recognition`` / ``learning_annotations``，导入路径与对象身份保持不变。


用户需求：识别认错的牌（例如把北风认成南风）、谁打出的牌、碰/吃/杠等动作，
可以由用户纠正/标记，并且系统要“记住”、以后自动应用并越用越准。

本模块提供三层记忆，全部落在本地 SQLite + 图片样本目录（默认 ``data/learning/``，
可用 ``learning_dir`` 参数或环境变量 ``MAHJONG_LEARNING_DIR`` 覆盖）：

1. **纠正记忆**（表 ``corrections``）
   - ``hand``：某一时间点的整手牌纠正（预测序列 → 正确序列）；
   - ``table`` / ``table_hide``：桌面单张牌纠正（改牌名、改归属玩家）或忽略误检；
   - ``hand_tile`` / ``table`` 带 ``crop_path``：纠正时保存的牌面裁剪样本；
   - ``table_hide`` 带 ``crop_path``：忽略误检时保存的负样本（``mark_non_tile_rows`` 用它自动忽略
     长得像的检测，同一视频阈值 ``NON_TILE_MIN_SCORE``、跨视频 ``NON_TILE_MIN_SCORE_OTHER``）。
   以后打开同一视频的新会话时，识别结果会按时间窗 + 位置匹配自动叠加这些纠正
   （``apply_corrections_to_auto``），所以“纠正一次，下次还记得”。
2. **样本学习**（``TileLearner`` + ``apply_exemplar_overrides``）
   纠正时把认错牌的裁剪图保存到 ``crops/<video_key>/``；后续识别每一帧时，
   用轻量视觉相似度（归一化颜色/灰度描述子，桌面牌尝试 4 个旋转）与样本比对，
   高置信度匹配到已纠正样本时自动覆盖模型结果——不局限在纠正的那一秒，
   相似画面/后续帧里同类牌也会被自动纠正。样本图片也可直接用于以后微调模型。
3. **动作标记**（表 ``marks``）
   用户标记的出牌/吃/碰/明杠/暗杠/补杠/自摸/点炮会按视频保存，新会话自动回放成事件
   （``load_mark_events``），用于“哪家打出的”“碰/吃牌单独标记”并能跨会话保留。

所有函数都可通过 ``learning_dir`` / ``db_path`` 指向测试临时目录，不污染仓库数据。
"""
from __future__ import annotations

from .learning_core import (
    ANNOTATION_CONTEXTS,
    ANNOTATION_CONTEXT_LABELS,
    ANNOTATION_MIN_SCORE,
    ANNOTATION_MIN_SCORE_NONTILE,
    ANNOTATION_MIN_SCORE_NONTILE_OTHER,
    ANNOTATION_MIN_SCORE_OTHER,
    Any,
    Callable,
    DB_NAME,
    DEFAULT_LEARNING_DIR,
    EXEMPLAR_MARGIN,
    EXEMPLAR_MIN_SCORE,
    EXEMPLAR_SIZE,
    LEARNING_VERSION,
    LEGACY_VERSION,
    MOVED_NOTE,
    Mapping,
    NON_TILE_LABEL,
    NON_TILE_MIN_SCORE,
    NON_TILE_MIN_SCORE_OTHER,
    NON_TILE_SIZE,
    Optional,
    PROJECT_ROOT,
    Path,
    Sequence,
    _SCHEMA,
    _columns,
    _delete_crop,
    _now,
    _parse_box,
    _save_crop,
    _tile_distance,
    annotations,
    appearance_descriptor,
    closing,
    connect,
    crop_box,
    cv2,
    datetime,
    hashlib,
    init_schema,
    json,
    np,
    os,
    resolve_dir,
    schema_version,
    sqlite3,
    tile_descriptor,
    uuid,
    video_key,
)

from .learning_corrections import (
    TileLearner,
    _KIND_LABELS,
    _iou,
    _match_table_row,
    apply_corrections_to_auto,
    apply_exemplar_overrides,
    clear_corrections,
    copy,
    delete_correction,
    learning_summary,
    legacy_summary,
    list_corrections,
    lookup_track_fix,
    mark_non_tile_rows,
    purge_legacy,
    record_hand_correction,
    record_table_correction,
    shutil,
    threading,
)

from .learning_marks import (
    add_mark,
    delete_mark,
    list_marks,
    load_mark_events,
)

from .learning_recognition import (
    _SOURCE_PRIORITY,
    _source_rank,
    clear_recognition_data,
    clear_recognition_events,
    delete_recognition_event,
    delete_recognition_events_near,
    get_recognition_event,
    latest_hand_snapshot,
    list_recognition_events,
    recognition_summary,
    save_hand_snapshot,
    save_recognition_event,
    save_recognition_rows,
    saved_max_ids,
    saved_near,
    update_recognition_event,
    update_recognition_event_player,
)

from .learning_annotations import (
    AnnotationLearner,
    _default_annotation_embedding,
    annotations_count,
    apply_annotation_overrides,
    contextlib,
    delete_annotation,
    list_annotations,
    record_annotation,
)

__all__ = [
    "ANNOTATION_CONTEXTS",
    "ANNOTATION_CONTEXT_LABELS",
    "ANNOTATION_MIN_SCORE",
    "ANNOTATION_MIN_SCORE_NONTILE",
    "ANNOTATION_MIN_SCORE_NONTILE_OTHER",
    "ANNOTATION_MIN_SCORE_OTHER",
    "AnnotationLearner",
    "Any",
    "Callable",
    "DB_NAME",
    "DEFAULT_LEARNING_DIR",
    "EXEMPLAR_MARGIN",
    "EXEMPLAR_MIN_SCORE",
    "EXEMPLAR_SIZE",
    "LEARNING_VERSION",
    "LEGACY_VERSION",
    "MOVED_NOTE",
    "Mapping",
    "NON_TILE_LABEL",
    "NON_TILE_MIN_SCORE",
    "NON_TILE_MIN_SCORE_OTHER",
    "NON_TILE_SIZE",
    "Optional",
    "PROJECT_ROOT",
    "Path",
    "Sequence",
    "TileLearner",
    "_KIND_LABELS",
    "_SCHEMA",
    "_SOURCE_PRIORITY",
    "_columns",
    "_default_annotation_embedding",
    "_delete_crop",
    "_iou",
    "_match_table_row",
    "_now",
    "_parse_box",
    "_save_crop",
    "_source_rank",
    "_tile_distance",
    "add_mark",
    "annotations",
    "annotations_count",
    "appearance_descriptor",
    "apply_annotation_overrides",
    "apply_corrections_to_auto",
    "apply_exemplar_overrides",
    "clear_corrections",
    "clear_recognition_data",
    "clear_recognition_events",
    "closing",
    "connect",
    "contextlib",
    "copy",
    "crop_box",
    "cv2",
    "datetime",
    "delete_annotation",
    "delete_correction",
    "delete_mark",
    "delete_recognition_event",
    "delete_recognition_events_near",
    "get_recognition_event",
    "hashlib",
    "init_schema",
    "json",
    "latest_hand_snapshot",
    "learning_summary",
    "legacy_summary",
    "list_annotations",
    "list_corrections",
    "list_marks",
    "list_recognition_events",
    "load_mark_events",
    "lookup_track_fix",
    "mark_non_tile_rows",
    "np",
    "os",
    "purge_legacy",
    "recognition_summary",
    "record_annotation",
    "record_hand_correction",
    "record_table_correction",
    "resolve_dir",
    "save_hand_snapshot",
    "save_recognition_event",
    "save_recognition_rows",
    "saved_max_ids",
    "saved_near",
    "schema_version",
    "shutil",
    "sqlite3",
    "threading",
    "tile_descriptor",
    "update_recognition_event",
    "update_recognition_event_player",
    "uuid",
    "video_key",
]
