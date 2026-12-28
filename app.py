# -*- coding: utf-8 -*-
"""Mahjong AI｜海南麻将离线复盘工作台（Streamlit）。

运行：
    streamlit run app.py

当前版本聚焦：
- 视频上传、元信息、抽帧（旋转/裁剪/缩放/帧清单）；
- 人工标注与纠错（多张副露、来源玩家、参考帧时间戳、确认/取消确认、撤销、删除）；
- 标准牌局 JSON 读写与 CSV 导出；
- 公开牌局状态机、四家牌河/副露/暗手张数、牌张数量守恒报告；
- 剩余牌池统计与均匀蒙特卡洛基线（明确标注未校准）。
"""
from __future__ import annotations

import json
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from mahjong.annotation import (
    annotation_checklist,
    build_manual_event,
    check_event_draft,
    nearest_frame,
)
from mahjong.demo import build_demo_document
from mahjong.errors import MahjongError
from mahjong.events import (
    ACTION_LABELS,
    ACTIONS,
    Event,
    MELD_ACTIONS,
    PLAYERS,
)
from mahjong.game_io import GameDocument
from mahjong.inference import remaining_tile_counts
from mahjong.live import (
    DOC_MODE,
    SIM_MODE,
    SYNC_MODE,
    analyze_state,
    build_replay_document,
)
from mahjong.live_server import (
    get_existing_live_server,
    get_live_server,
)
from mahjong.probability import InferenceRequest, UniformMonteCarloPredictor
from mahjong.replay import ReplaySession
from mahjong.rules import (
    RuleSet,
    config_warnings,
    event_warnings,
    load_rules,
    validate_event_errors,
)
from mahjong.tiles import ALL_TILE_NAMES, format_tiles, parse_tiles, sort_tiles
from mahjong.video import (
    VideoFrameReader,
    extract_frames_detailed,
    load_frame_manifest,
    read_frame_at_time,
    save_frame_image,
    video_info,
)

ROOT = Path(__file__).parent
RULES_PATH = ROOT / "config" / "hainan_rules.json"
DATA_DIR = ROOT / "data"
UPLOADS = DATA_DIR / "uploads"
FRAMES = DATA_DIR / "frames"
GAMES = DATA_DIR / "games"
for _folder in (UPLOADS, FRAMES, GAMES):
    _folder.mkdir(parents=True, exist_ok=True)

NO_TILE = "（不填）"
NO_PLAYER = "（无 / 自动推断）"
LOCAL_VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v", ".avi", ".mkv")

st.set_page_config(page_title="Mahjong AI｜离线复盘", layout="wide")


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

def _flash(kind: str, text: str) -> None:
    """在下一次 rerun 后显示一次性提示。"""
    st.session_state["_flash"] = (kind, text)


def _is_new_streamlit() -> bool:
    try:
        parts = [int(p) for p in st.__version__.split(".")[:2]]
        return tuple(parts) >= (1, 49)
    except Exception:
        return True


def _stretch_kwargs() -> dict[str, Any]:
    """兼容不同 Streamlit 版本的表格全宽参数（1.49+ 使用 width='stretch'）。"""
    if _is_new_streamlit():
        return {"width": "stretch"}
    return {"use_container_width": True}


def _image_stretch_kwargs() -> dict[str, Any]:
    """兼容不同 Streamlit 版本的图片全宽参数。"""
    if _is_new_streamlit():
        return {"width": "stretch"}
    return {"use_column_width": True}


def _show_flash() -> None:
    flash = st.session_state.pop("_flash", None)
    if not flash:
        return
    kind, text = flash
    if kind == "success":
        st.success(text)
    elif kind == "warning":
        st.warning(text)
    elif kind == "error":
        st.error(text)
    else:
        st.info(text)


def _cleanup_live_session() -> None:
    """注销本地实时分析大屏会话（不会停止本地服务线程）。"""
    session_id = st.session_state.get("live_session_id")
    if session_id:
        server = get_existing_live_server()
        if server is not None:
            server.unregister_session(session_id)
    st.session_state["live_session_id"] = None
    st.session_state["live_base_url"] = None
    st.session_state.pop("_live_error", None)


def _close_rt_reader() -> None:
    reader = st.session_state.get("rt_reader")
    if reader is not None:
        try:
            reader.close()
        except Exception:
            reader = None
    st.session_state["rt_reader"] = None


def _embed_iframe(url: str, height: int = 950) -> None:
    """嵌入本地实时分析大屏页面（新版 Streamlit 用 st.iframe，旧版回退 components.html）。"""
    if hasattr(st, "iframe"):
        try:
            st.iframe(url, width="stretch", height=height)
            return
        except TypeError:
            st.iframe(url, height=height)
            return
    components.html(
        f'<iframe src="{url}" title="Mahjong AI 实时分析大屏" '
        f'style="width:100%;height:{int(height)}px;border:0;border-radius:12px;'
        'background:#0b1020;display:block;" allowfullscreen></iframe>',
        height=int(height) + 10,
    )


def _fetch_live_snapshot(base_url: str, session_id: str, timestamp: float, width: int = 960) -> Any:
    """从本地实时服务取当前时点 JPEG 快照并解码为 BGR 帧（服务端即用即关，不长期占用视频文件）。"""
    import cv2

    url = f"{base_url}/frame/{session_id}?t={float(timestamp):.3f}&w={int(width)}"
    with urllib.request.urlopen(url, timeout=8) as response:
        payload = response.read()
    array = np.frombuffer(payload, dtype=np.uint8)
    frame = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError("快照解码失败")
    return frame


def _reset_annotation_state() -> None:
    st.session_state["ref_frame"] = None
    st.session_state["frame_manifest"] = None
    st.session_state["frame_paths"] = []
    st.session_state["prediction"] = None
    st.session_state.pop("ev_timestamp", None)
    st.session_state["_applied_ref_id"] = None
    # 实时模拟与纠错相关状态
    _cleanup_live_session()
    _close_rt_reader()
    st.session_state["replay"] = None
    st.session_state["rt_replay_video"] = None
    st.session_state["rt_replay_doc"] = None
    st.session_state.pop("rt_replay_mode", None)
    st.session_state["rt_prediction"] = None
    st.session_state["rt_frame_cache"] = None
    st.session_state.pop("pending_annotation_time", None)
    st.session_state.pop("pending_edit_event_id", None)


def _local_videos() -> list[Path]:
    """列出 data/uploads 中可直接使用的本地视频。"""
    if not UPLOADS.exists():
        return []
    return sorted(
        [p for p in UPLOADS.iterdir() if p.is_file() and p.suffix.lower() in LOCAL_VIDEO_SUFFIXES],
        key=lambda p: p.name,
    )


def _get_video_info_cached(path: str | Path) -> dict[str, Any]:
    """缓存视频元信息，避免界面每次 rerun 都重新打开大视频。"""
    cache = st.session_state.setdefault("_video_info_cache", {})
    key = str(path)
    if key not in cache:
        cache[key] = video_info(key)
    return cache[key]


def _format_seconds(seconds: float) -> str:
    """把秒数格式化为 MM:SS 或 HH:MM:SS。"""
    total = max(0, int(round(float(seconds))))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


_SEAT_EN = {"我": "ME", "下家": "NEXT", "对家": "ACROSS", "上家": "PREV"}


def _draw_sim_hud(frame: Any, replay: ReplaySession, state: Any, visible_count: int, conserved: bool) -> Any:
    """在画面上叠加简洁的模拟眼镜 HUD（只使用 ASCII 字符，避免 OpenCV 中文字体问题）。"""
    import cv2

    height, width = frame.shape[:2]
    overlay = frame.copy()
    box_w = min(width - 24, 430)
    box_h = 104
    cv2.rectangle(overlay, (12, 12), (12 + box_w, 12 + box_h), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.45, frame, 0.55, 0)
    status = state.status.upper() if conserved else "CHECK"
    lines = [
        f"MAHJONG AI  |  T {_format_seconds(replay.current_time)}",
        f"WALL {state.wall_remaining}   EVENTS {visible_count}",
        f"TURN {_SEAT_EN.get(state.current_player, '?')}   STATUS {status}",
    ]
    colors = [(120, 255, 170), (255, 255, 255), (255, 255, 255) if conserved else (80, 80, 255)]
    for idx, (line, color) in enumerate(zip(lines, colors)):
        cv2.putText(
            frame, line, (26, 40 + idx * 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.62 if idx == 0 else 0.52, color, 1, cv2.LINE_AA,
        )
    return frame


def _format_event_option(event: Event) -> str:
    confirmed = "已确认" if event.confirmed else "待确认"
    tiles_text = format_tiles(event.tiles) if event.tiles else "无牌"
    return (
        f"#{event.seq} | {event.timestamp:.2f}s | {event.player} {event.action_label} "
        f"{tiles_text} | {confirmed}"
    )


def _brief_event_dict(data: Optional[dict[str, Any]]) -> str:
    """把纠错日志中的事件字典压缩成一行中文摘要。"""
    if not data:
        return "（无）"
    tiles = data.get("tiles") or ([data.get("tile")] if data.get("tile") else [])
    tiles_text = format_tiles(tiles) if tiles else "无牌"
    return (
        f"{float(data.get('timestamp', 0.0)):.2f}s {data.get('player', '')} "
        f"{ACTION_LABELS.get(data.get('action'), data.get('action', ''))} {tiles_text}"
    ).strip()


def _meld_text(meld: dict[str, Any]) -> str:
    text = f"{ACTION_LABELS.get(meld.get('type'), meld.get('type'))} {format_tiles(meld.get('tiles', []))}"
    if meld.get("concealed"):
        text += "（暗杠，牌面不公开）"
    if meld.get("from_player"):
        text += f"（来自{meld['from_player']}）"
    return text


def _parse_own_hand(text: str, rules: dict[str, Any]) -> list[str]:
    if not text or not text.strip():
        return []
    normalized = text.replace("，", " ").replace(",", " ").replace("、", " ").replace("\n", " ")
    tokens = [t for t in normalized.split() if t]
    allowed = RuleSet(rules).tile_spec.tiles
    return parse_tiles(tokens, allowed_tiles=allowed)


def _set_document(doc: GameDocument, manifest: Optional[dict[str, Any]] = None) -> None:
    st.session_state.doc = doc
    _reset_annotation_state()
    if manifest is not None:
        st.session_state.frame_manifest = manifest
        st.session_state.frame_paths = [
            str(frame.get("path", "")) for frame in (manifest.get("frames") or [])
        ]


def _realtime_body(video_path_str: str, info: dict[str, Any]) -> None:
    """逐秒控制面板主体（每秒自动 tick 一次，推进虚拟时钟）。

    流畅播放由上方“实时分析大屏”承担；这里保留步进、事件录入、概率基线与纠错联动，
    并通过常开解码器 ``VideoFrameReader`` 读取画面，避免反复打开视频造成卡顿。
    """
    replay: Optional[ReplaySession] = st.session_state.get("replay")
    if replay is None:
        st.info("尚未开始模拟。")
        return
    replay_doc: GameDocument = replay.doc
    is_simulated = st.session_state.get("rt_replay_mode") == SIM_MODE

    # 播放中：按真实经过时间推进虚拟时钟（replay.advance 内部做上限保护）
    if replay.playing:
        replay.advance()
        st.session_state["rt_prediction"] = None

    visible = replay.events_up_to()
    state = replay.state_at_current()
    conservation = state.conservation_report()

    # ------------------------------------------------------------------ 顶部指标
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("虚拟时间", _format_seconds(replay.current_time))
    m2.metric("片段", f"{_format_seconds(replay.start_time)} ~ {_format_seconds(replay.end_time)}")
    m3.metric("可见事件", f"{len(visible)} / {len(replay_doc.events)}")
    m4.metric("牌墙剩余", str(state.wall_remaining))
    m5.metric("守恒校验", "通过" if conservation["ok"] else "失败")
    st.progress(replay.progress)
    st.caption(
        f"当前虚拟时间：{replay.current_time:.3f}s｜未来事件已隐藏：{replay.future_events_count()} 条"
        "（只使用当前时点及之前的事件，避免偷看未来）"
        + ("｜当前为模拟推演数据（演示模式），非真实识牌结果" if is_simulated else "｜数据源：当前牌局事件")
    )

    # ------------------------------------------------------------------ 播放控制
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        if st.button("⏸ 暂停" if replay.playing else "▶ 播放", key="rt_play_btn", type="primary"):
            replay.toggle()
            st.rerun()
    with c2:
        if st.button(f"前进 {int(replay.step_seconds)}s", key="rt_step_fwd"):
            replay.step()
            st.session_state["rt_prediction"] = None
            st.rerun()
    with c3:
        if st.button(f"后退 {int(replay.step_seconds)}s", key="rt_step_back"):
            replay.step(-replay.step_seconds)
            st.session_state["rt_prediction"] = None
            st.rerun()
    with c4:
        if st.button("回到片段起点", key="rt_reset_btn"):
            replay.reset()
            st.session_state["rt_prediction"] = None
            st.rerun()
    with c5:
        speed_options = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
        if replay.speed not in speed_options:
            speed_options.append(replay.speed)
            speed_options.sort()
        speed_value = st.selectbox(
            "播放速度", speed_options, index=speed_options.index(replay.speed), key="rt_speed",
        )
        replay.speed = float(speed_value)
        step_options = [1, 2, 5, 10]
        if int(replay.step_seconds) not in step_options:
            step_options.append(int(replay.step_seconds))
            step_options.sort()
        step_value = st.selectbox(
            "单步秒数", step_options, index=step_options.index(int(replay.step_seconds)), key="rt_step",
        )
        replay.step_seconds = float(step_value)

    # ------------------------------------------------------------------ 当前画面 + 状态
    frame_col, state_col = st.columns([3, 2])
    with frame_col:
        hud_enabled = st.checkbox("显示模拟眼镜 HUD 叠加", value=True, key="rt_hud_on")
        cache = st.session_state.get("rt_frame_cache")
        cache_key = (video_path_str, round(replay.current_time, 3), bool(hud_enabled))
        frame_rgb = None
        if isinstance(cache, tuple) and len(cache) == 2 and cache[0] == cache_key:
            frame_rgb = cache[1]
        else:
            try:
                import cv2

                frame = None
                live_sid = st.session_state.get("live_session_id")
                live_base = st.session_state.get("live_base_url")
                if live_sid and live_base:
                    try:
                        frame = _fetch_live_snapshot(live_base, live_sid, replay.current_time)
                    except Exception:
                        frame = None
                if frame is None:
                    reader = st.session_state.get("rt_reader")
                    if reader is None or getattr(reader, "path", None) != str(video_path_str):
                        _close_rt_reader()
                        reader = VideoFrameReader(video_path_str)
                        st.session_state["rt_reader"] = reader
                    frame = reader.read_at(replay.current_time)
                height, width = frame.shape[:2]
                target_width = 960
                if width > target_width:
                    frame = cv2.resize(
                        frame, (target_width, int(height * target_width / width)),
                        interpolation=cv2.INTER_AREA,
                    )
                if hud_enabled:
                    frame = _draw_sim_hud(frame, replay, state, len(visible), conservation["ok"])
                frame_rgb = frame[:, :, ::-1].copy()
                st.session_state["rt_frame_cache"] = (cache_key, frame_rgb)
            except Exception as exc:
                st.warning(f"当前虚拟时间画面读取失败：{exc}")
        if frame_rgb is not None:
            st.image(
                frame_rgb,
                caption=f"模拟智能眼镜第一视角｜虚拟时间 {_format_seconds(replay.current_time)}（{replay.current_time:.3f}s）",
                channels="RGB",
                **_image_stretch_kwargs(),
            )

    with state_col:
        st.markdown("**当前时点状态（只基于已发生事件）**")
        if state.result:
            result = state.result
            from_text = f"，放炮者：{result.get('from_player')}" if result.get("from_player") else ""
            st.success(
                f"结果：{result.get('winner')} 以 {ACTION_LABELS.get(result.get('type'), result.get('type'))} "
                f"胡 {result.get('tile')}{from_text}"
            )
        player_rows = []
        for player in state.players:
            player_rows.append({
                "玩家": player,
                "暗手": state.hand_counts[player],
                "牌河": " ".join(state.discards[player]) or "（空）",
                "副露": "；".join(_meld_text(m) for m in state.melds[player]) or "（无）",
            })
        st.dataframe(pd.DataFrame(player_rows), hide_index=True, **_stretch_kwargs())
        if state.warnings:
            with st.expander(f"状态提醒（{len(state.warnings)} 条）"):
                for item in state.warnings[:20]:
                    st.warning(item["message"])
        if not conservation["ok"]:
            st.error(
                f"牌张不守恒：牌墙={conservation['wall_remaining']}，"
                f"超限={conservation['tile_overflows']}，负手牌={conservation['hand_negative']}"
            )
        with st.expander("实时分析提示（公开信息 + 启发式）", expanded=True):
            live_data = analyze_state(
                state,
                visible,
                replay_doc.effective_rules(),
                replay.current_time,
                is_simulated=is_simulated,
                future_hidden=replay.future_events_count(),
            )
            for note in live_data["analysis_notes"]:
                st.write(f"- {note}")

    # ------------------------------------------------------------------ 最近事件
    st.markdown("**当前时点之前的事件（最近 8 条）**")
    if visible:
        recent_rows = []
        for event in visible[-8:]:
            recent_rows.append({
                "时间(s)": event.timestamp,
                "玩家": event.player,
                "动作": event.action_label,
                "关键牌": event.tile or "",
                "完整牌张": format_tiles(event.tiles) if event.tiles else "",
                "来源": event.from_player or "",
                "已确认": event.confirmed,
                "备注": event.note,
            })
        st.dataframe(pd.DataFrame(recent_rows), hide_index=True, **_stretch_kwargs())
    else:
        st.caption("当前时点之前还没有事件。点击下方按钮把当前时间带入“牌局事件”页开始补录。")

    # ------------------------------------------------------------------ 操作：补录/纠错/分析
    a1, a2, a3 = st.columns(3)
    with a1:
        if st.button("把当前时间带入事件录入", key="rt_to_event"):
            replay.pause()
            st.session_state["pending_annotation_time"] = float(replay.current_time)
            st.session_state["rt_prediction"] = None
            _flash("info", "已把当前虚拟时间写入“牌局事件”页的时间输入框，请切换到该页补录。")
            st.rerun()
    with a2:
        if st.button("对当前时点运行概率基线", key="rt_run_pred"):
            try:
                doc_rules_now = replay_doc.effective_rules()
                request = InferenceRequest.from_state(
                    state, doc_rules_now, own_hand=None, seed=7, information_set="system",
                )
                prediction = UniformMonteCarloPredictor(n_samples=300, seed=7).predict(request)
                st.session_state["rt_prediction"] = (float(replay.current_time), prediction)
            except Exception as exc:
                st.session_state["rt_prediction"] = None
                st.error(f"概率基线运行失败：{exc}")
            st.rerun()
    with a3:
        st.caption("发现分析不对？在下方选择事件带到“牌局事件”页纠错；保存后后续状态会自动重算。")

    if visible:
        visible_ids = [e.event_id for e in visible]
        b1, b2 = st.columns([4, 1])
        with b1:
            rt_selected = st.selectbox(
                "选择当前时点之前的事件",
                options=visible_ids,
                format_func=lambda eid: _format_event_option(replay_doc.get_event(eid)) if replay_doc.get_event(eid) else eid,
                key="rt_event_select",
            )
        with b2:
            st.write("")
            st.write("")
            if st.button("带到纠错区", key="rt_to_edit"):
                replay.pause()
                st.session_state["pending_edit_event_id"] = rt_selected
                st.session_state["pending_annotation_time"] = float(replay.current_time)
                st.session_state["rt_prediction"] = None
                _flash("info", "已定位事件，请切换到“牌局事件”页的“纠错编辑选中事件”修改并保存。")
                st.rerun()

    # ------------------------------------------------------------------ 当前时点概率基线
    rt_pred = st.session_state.get("rt_prediction")
    if rt_pred is not None:
        pred_time, prediction = rt_pred
        with st.expander(
            f"当前时点概率基线（计算于 {_format_seconds(pred_time)}，calibrated={prediction.calibrated}）",
            expanded=True,
        ):
            for warning_text in prediction.warnings:
                st.warning(warning_text)
            for assumption in prediction.assumptions:
                st.write(f"- {assumption}")
            for player in prediction.opponents:
                top = prediction.top_tiles(player, n=5)
                st.write(
                    f"**{player}**：" + "，".join(
                        f"{tile} P(持有≥1)={belief.p_present:.3f}" for tile, belief in top
                    )
                )

    # ------------------------------------------------------------------ 当前时点前相关纠错
    corrections = replay.corrections_up_to()
    if corrections:
        with st.expander(f"当前时点前相关纠错记录（{len(corrections)} 条）", expanded=False):
            corr_rows = []
            for record in corrections[-10:]:
                before = record.get("before") or {}
                after = record.get("after") or {}
                corr_rows.append({
                    "时间": record.get("created_at", ""),
                    "动作": record.get("action", ""),
                    "原事件": f"{before.get('player', '')} {ACTION_LABELS.get(before.get('action'), before.get('action', ''))} {before.get('tile', '')}",
                    "新事件": "（已删除）" if not after else f"{after.get('player', '')} {ACTION_LABELS.get(after.get('action'), after.get('action', ''))} {after.get('tile', '')}",
                    "原因": record.get("reason", ""),
                })
            st.dataframe(pd.DataFrame(corr_rows), hide_index=True, **_stretch_kwargs())


# Streamlit 1.37+ 支持 fragment 定时刷新；旧版本退化为普通面板（仍可手动步进）
realtime_fragment = st.fragment(run_every=1.0)(_realtime_body) if hasattr(st, "fragment") else _realtime_body


# ---------------------------------------------------------------------------
# 初始化与规则
# ---------------------------------------------------------------------------

rules_config = load_rules(RULES_PATH)
current_rule_set = RuleSet(rules_config)

if "doc" not in st.session_state:
    st.session_state.doc = GameDocument.create_new(rules_config)
if "frame_manifest" not in st.session_state:
    st.session_state.frame_manifest = None
if "frame_paths" not in st.session_state:
    st.session_state.frame_paths = []
if "ref_frame" not in st.session_state:
    st.session_state.ref_frame = None
if "prediction" not in st.session_state:
    st.session_state.prediction = None
if "_applied_ref_id" not in st.session_state:
    st.session_state["_applied_ref_id"] = None
if "replay" not in st.session_state:
    st.session_state.replay = None
if "rt_prediction" not in st.session_state:
    st.session_state.rt_prediction = None
if "rt_frame_cache" not in st.session_state:
    st.session_state.rt_frame_cache = None
if "rt_replay_video" not in st.session_state:
    st.session_state["rt_replay_video"] = None
if "rt_replay_doc" not in st.session_state:
    st.session_state["rt_replay_doc"] = None
if "rt_reader" not in st.session_state:
    st.session_state["rt_reader"] = None
if "live_session_id" not in st.session_state:
    st.session_state["live_session_id"] = None
if "live_base_url" not in st.session_state:
    st.session_state["live_base_url"] = None

doc: GameDocument = st.session_state.doc

st.title("Mahjong AI｜麻将规则库与智能眼镜模拟工作台")
st.caption(
    "当前版本：智能眼镜模拟（先选择玩法 → 第一视角视频 HUD：记牌器 / 本家手牌 / 规则校验 / 危险牌；"
    "真实事件同步、不编造牌面）+ 规则知识库（海南麻将 / 齐齐哈尔麻将）+ 人工标注/纠错留痕 + 标准牌局 JSON + 状态机/守恒/概率基线接口。"
    "自动识牌模型、完整胡牌/番种/听牌规则引擎、真实眼镜硬件端尚未实现；HUD 只显示人工录入/已标注的真实事件。"
)

# ---------------------------------------------------------------------------
# 侧边栏：牌局文件
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("牌局文件")
    st.write(f"当前牌局：`{doc.game_id}`")
    st.write(f"规则：{doc.rules_snapshot.get('name', doc.rules_id)}")
    st.write(f"事件：{len(doc.events)} 条")

    uploaded_json = st.file_uploader("载入标准牌局 JSON", type=["json"], key="json_uploader")
    if uploaded_json is not None and st.button("载入上传的牌局"):
        try:
            text = uploaded_json.getvalue().decode("utf-8-sig")
            loaded = GameDocument.from_json(text)
            _set_document(loaded, loaded.frame_manifest)
            _flash("success", f"已载入牌局 {loaded.game_id}（{len(loaded.events)} 条事件）。")
            st.rerun()
        except Exception as exc:  # 界面层统一提示
            st.error(f"载入失败：{exc}")

    if st.button("新建空白牌局"):
        _set_document(GameDocument.create_new(rules_config))
        _flash("info", "已新建空白牌局。")
        st.rerun()

    if st.button("载入合成示例牌局"):
        demo_doc = build_demo_document(RULES_PATH)
        _set_document(demo_doc)
        _flash("info", "已载入合成示例牌局（含摸、打、碰、暗杠、自摸，非真实视频标注）。")
        st.rerun()

    st.divider()
    st.download_button(
        "下载牌局 JSON",
        data=(doc.to_json() + "\n").encode("utf-8"),
        file_name=f"{doc.game_id}.json",
        mime="application/json",
    )
    st.download_button(
        "下载事件 CSV",
        data=doc.to_csv_bytes(with_bom=True),
        file_name=f"{doc.game_id}_events.csv",
        mime="text/csv",
    )
    st.caption("标准牌局 JSON 是人工标注、自动识牌与概率回测之间的统一数据格式。")

# ---------------------------------------------------------------------------
# 全局一次性提示（放在标签页之前，避免 rerun 后提示被隐藏）
# ---------------------------------------------------------------------------
_show_flash()

# ---------------------------------------------------------------------------
# 标签页
# ---------------------------------------------------------------------------

tab_realtime, tab_video, tab_events, tab_analysis, tab_help = st.tabs(
    ["实时模拟（眼镜视角）", "视频与画面", "牌局事件", "牌池与概率基线", "项目说明"]
)

# ===========================================================================
# 0. 实时模拟（眼镜视角）
# ===========================================================================
with tab_realtime:
    st.markdown("### 智能眼镜模拟（先选择玩法）")
    st.caption(
        "推荐入口：先选择麻将玩法（海南麻将 / 齐齐哈尔麻将 …），再进入模拟智能眼镜 HUD 画面："
        "第一视角视频 + 自动识别本家手牌与桌面可见牌 + 记牌器 + 手牌分析（向听/进张/推荐打牌）+ 暗牌概率推断。"
        "自动识别由本地 ONNX 视觉模型完成，被手遮挡或倾斜的牌可能漏检/误判，可用【录入】修正或作为兜底。"
    )
    try:
        _entry_server = get_live_server()
        _embed_iframe(f"{_entry_server.base_url}/", height=800)
        st.link_button("在新窗口打开：选择玩法 → 智能眼镜模拟", f"{_entry_server.base_url}/")
    except Exception as exc:
        st.warning(f"智能眼镜入口启动失败：{exc}")
    st.divider()
    st.subheader("离线调试面板（旧版实时模拟 / 人工录入）")
    st.caption(
        "浏览器内流畅播放（常驻解码 + MJPEG 推流）；播放时自动记录每家出牌、牌河、副露，并实时给出听牌风险与危险牌提示（启发式）。"
        "默认使用“真实事件同步”（不生成模拟牌面）；如需查看旧版演示效果，可在“分析数据源”中手动切换到“模拟推演（演示）”。"
    )
    rt_upload = st.file_uploader(
        "上传视频（≤200MB 可直接上传；更大的视频请复制到 data/uploads/ 后在下方选择）",
        type=["mp4", "mov", "m4v", "mkv", "avi"],
        key="rt_video_uploader",
    )
    if rt_upload is not None:
        target_path = UPLOADS / Path(rt_upload.name).name
        payload = rt_upload.getvalue()
        sig = (target_path.name, len(payload))
        if st.session_state.get("_rt_uploaded_sig") != sig:
            if (not target_path.exists()) or target_path.stat().st_size != len(payload):
                target_path.write_bytes(payload)
            st.session_state["_rt_uploaded_sig"] = sig
            st.session_state["_pending_rt_video"] = target_path.name

    pending_rt_video = st.session_state.pop("_pending_rt_video", None)
    local_videos = _local_videos()
    if pending_rt_video and any(p.name == pending_rt_video for p in local_videos):
        # 必须在下方 selectbox 创建前写入，才能切换默认选中项
        st.session_state["rt_video_name"] = pending_rt_video

    if not local_videos:
        st.info("data/uploads/ 下没有本地视频。请先在上方上传，或把视频复制到 data/uploads/。")
    else:
        video_names = [p.name for p in local_videos]
        default_video_idx = 0
        current_rt_name = st.session_state.get("rt_video_name")
        if current_rt_name in video_names:
            default_video_idx = video_names.index(current_rt_name)
        selected_rt_name = st.selectbox(
            "选择 data/uploads 中的第一视角视频（直接读取，无需重复上传）",
            video_names, index=default_video_idx, key="rt_video_name",
        )
        video_path_rt = UPLOADS / selected_rt_name
        info_rt: Optional[dict[str, Any]] = None
        try:
            info_rt = _get_video_info_cached(video_path_rt)
            st.caption(
                f"视频：{selected_rt_name}｜时长 {_format_seconds(info_rt['duration_seconds'])}"
                f"（{info_rt['duration_seconds']:.1f}s）｜{info_rt['width']}×{info_rt['height']}｜"
                f"{info_rt['fps']:.2f}fps｜编码 {info_rt.get('codec') or '未知'}"
            )
        except Exception as exc:
            st.error(f"视频信息读取失败：{exc}")

        replay = st.session_state.get("replay")
        if replay is not None and st.session_state.get("rt_replay_video") != str(video_path_rt):
            _cleanup_live_session()
            _close_rt_reader()
            st.session_state.replay = None
            st.session_state["rt_replay_doc"] = None
            st.session_state.pop("rt_replay_mode", None)
            st.session_state["rt_prediction"] = None
            st.session_state["rt_frame_cache"] = None
            replay = None

        if info_rt is not None:
            if replay is None:
                st.markdown("**选择要模拟的片段与数据源**")
                video_key = f"{video_names.index(selected_rt_name)}"
                recipe_preset = st.selectbox(
                    "识别配置预设",
                    ["cpu_river_fast", "cpu_river_fast_rel", "prod_default"],
                    format_func=lambda k: {
                        "cpu_river_fast": "CPU 加速牌河预设（wide_once单次宽桌检测提速 + 关旧硬冻稳定器 + 放宽手牌空复核 + 去fast误触发）",
                        "cpu_river_fast_rel": "CPU加速+位移解绑（新验证：在加速预设上退役漂离锚点60px超3帧的旧绑定，实测配对Top1 +15~17pp；近中景60-100s推荐）",
                        "prod_default": "生产原默认开关（对照用：旧硬冻稳定器开、原整帧+ROI与手牌节奏；CPU机滞后与fast比例偏高）",
                    }[k],
                    key=f"rt_recipe_preset_{video_key}",
                    help="预设按会话隔离生效（会话级 flag_overrides），不修改全局环境变量；注意：切换下拉框后需重新点击“开始实时模拟”才会作用于新会话。",
                )
                sc1, sc2, sc3, sc4 = st.columns([1, 1, 1.6, 0.8])
                with sc1:
                    _dur_rt = max(1.0, float(info_rt["duration_seconds"] or 300.0))
                    start_t = st.number_input(
                        "起始时间（秒）", min_value=0.0,
                        max_value=float(info_rt["duration_seconds"]),
                        value=min(60.0, max(0.0, _dur_rt - 10.0)), step=1.0, key=f"rt_start_input_{video_key}",
                        help="默认从 60s 开始（60–100s 为密集出牌与标注段），可自行改成任意时刻。",
                    )
                with sc2:
                    seg_len = st.number_input(
                        "片段长度（秒）", min_value=10.0, max_value=7200.0,
                        value=180.0, step=30.0, key=f"rt_len_input_{video_key}",
                    )
                with sc3:
                    mode_labels = {
                        SYNC_MODE: "真实事件同步（推荐：只显示人工录入/标注事件，不编造牌面）",
                        SIM_MODE: "模拟推演（演示：自动生成四家出牌，仅调试用）",
                        DOC_MODE: "当前牌局事件（人工录入 / 已载入）",
                    }
                    selected_mode = st.selectbox(
                        "分析数据源",
                        [SYNC_MODE, SIM_MODE, DOC_MODE],
                        format_func=lambda m: mode_labels[m],
                        index=0,
                        key=f"rt_mode_{video_key}",
                        help="尚无自动识牌模型：“真实事件同步”只显示人工录入/标注事件（不会在开局前编造牌面）；“模拟推演”仅用于调试旧版演示效果。",
                    )
                with sc4:
                    st.write("")
                    st.write("")
                    if st.button("开始实时模拟", type="primary", key="rt_start_btn"):
                        end_t = min(float(info_rt["duration_seconds"]), float(start_t) + float(seg_len))
                        if end_t <= float(start_t):
                            st.error("起始时间已到视频结尾，请调小起始时间。")
                        else:
                            _cleanup_live_session()
                            _close_rt_reader()
                            seed = zlib.crc32(f"{selected_rt_name}:{float(start_t):.1f}".encode("utf-8"))
                            replay_doc, _ = build_replay_document(
                                doc,
                                start_time=float(start_t),
                                end_time=end_t,
                                mode=selected_mode,
                                seed=seed,
                                video_name=selected_rt_name,
                            )
                            st.session_state.replay = ReplaySession(
                                replay_doc,
                                start_time=float(start_t),
                                end_time=end_t,
                                current_time=float(start_t),
                                speed=1.0,
                                step_seconds=1.0,
                            )
                            st.session_state["rt_replay_doc"] = replay_doc
                            st.session_state["rt_replay_mode"] = selected_mode
                            st.session_state["rt_replay_video"] = str(video_path_rt)
                            st.session_state["rt_prediction"] = None
                            st.session_state["rt_frame_cache"] = None
                            # 启动本地实时分析大屏服务（失败时自动回退到逐秒面板）
                            try:
                                server = get_live_server()
                                if recipe_preset == "cpu_river_fast":
                                    from mahjong.river_live_preset import cpu_river_preset_env as _cp_env
                                    _preset_ov = _cp_env()
                                    _preset_ov["MAHJONG_RELEASE_DRIFTED_LOCK"] = "0"
                                elif recipe_preset == "cpu_river_fast_rel":
                                    from mahjong.locked_label_audit import cpu_river_fast_rel_preset_env as _cp_rel_env
                                    _preset_ov = _cp_rel_env()
                                else:
                                    _preset_ov = {
                                        "MAHJONG_RIVER_STABILIZER": "1",
                                        "MAHJONG_RELEASE_DRIFTED_LOCK": "0",
                                        "MAHJONG_RIVER_DISPLAY_HOLD": "0",
                                        "MAHJONG_CPU_SPEEDUP": "0",
                                        "MAHJONG_CLEAN_COPIES_FIXES": "0",
                                        "MAHJONG_SURGICAL_REFRESH": "0",
                                        "MAHJONG_HAND_RECHECK_GAP": "1.2",
                                        "MAHJONG_HAND_V2_GAP_S": "0.6",
                                        "MAHJONG_ROI_GAP": "1.0",
                                        "MAHJONG_NORMAL_TABLE_MODE": "default",
                                        "MAHJONG_FAST_BUCKET_FIX": "0",
                                        "MAHJONG_LOCK_RECHECK": "0",
                                    }
                                session_id = server.register_session(
                                    str(video_path_rt),
                                    replay_doc,
                                    float(start_t),
                                    end_t,
                                    mode=selected_mode,
                                    video_name=selected_rt_name,
                                    auto_enabled=True,
                                    flag_overrides=_preset_ov,
                                )
                                st.session_state["rt_recipe_preset_used"] = recipe_preset
                                st.session_state["live_session_id"] = session_id
                                st.session_state["live_base_url"] = server.base_url
                                st.session_state.pop("_live_error", None)
                            except Exception as exc:  # 界面层统一降级提示
                                st.session_state["live_session_id"] = None
                                st.session_state["live_base_url"] = None
                                st.session_state["_live_error"] = str(exc)
                            mode_text = {
                                SYNC_MODE: "真实事件同步",
                                SIM_MODE: "模拟推演（演示）",
                                DOC_MODE: "当前牌局事件",
                            }.get(selected_mode, selected_mode)
                            _flash(
                                "info",
                                f"实时分析已开始：{_format_seconds(start_t)} ~ {_format_seconds(end_t)}，"
                                f"数据源：{mode_text}。",
                            )
                            st.rerun()
                st.info(
                    "点击“开始实时模拟”后，上方会出现流畅的实时分析大屏："
                    "播放时四家出牌记录、牌河、副露与危险牌提示会随时间自动更新；"
                    "大屏支持暂停、拖动、倍速，并可导出本片段全部出牌记录 CSV/JSON。"
                    "下方“逐秒控制面板”保留步进、事件录入、概率基线与纠错联动。"
                )
            else:
                session_id = st.session_state.get("live_session_id")
                base_url = st.session_state.get("live_base_url")
                if session_id and base_url:
                    live_url = f"{base_url}/glasses/{session_id}"
                    st.markdown(
                        "**智能眼镜模拟画面**（第一视角视频 + 记牌器 + 本家手牌 + 规则校验 + 危险牌）"
                    )
                    _embed_iframe(live_url, height=980)
                    _used_preset = st.session_state.get("rt_recipe_preset_used")
                    if _used_preset:
                        st.caption(f"当前实时会话配置预设：{_used_preset}（会话级参数隔离；如需换预设，请重选后重新点击“开始实时模拟”）")
                    st.caption(
                        f"大屏地址：{live_url}（仅本机访问，随工作台进程自动停止；画面为静音推流，"
                        "用于实时分析，原声可在“视频与画面”页播放）。"
                        "若内嵌页面没有自动刷新，可点击下方按钮在新窗口打开。"
                    )
                    st.link_button("在新窗口打开智能眼镜模拟画面", live_url)
                elif st.session_state.get("_live_error"):
                    st.warning(
                        "实时分析大屏服务启动失败，已回退到逐秒面板："
                        f"{st.session_state.get('_live_error')}"
                    )
                with st.expander("逐秒控制面板（步进 / 事件录入 / 概率基线 / 纠错联动）", expanded=True):
                    realtime_fragment(str(video_path_rt), info_rt)
                st.divider()
                if st.button("结束当前片段并重新选择", key="rt_end_btn"):
                    _cleanup_live_session()
                    _close_rt_reader()
                    st.session_state.replay = None
                    st.session_state["rt_replay_doc"] = None
                    st.session_state.pop("rt_replay_mode", None)
                    st.session_state["rt_prediction"] = None
                    st.session_state["rt_frame_cache"] = None
                    st.rerun()

# ===========================================================================
# 1. 视频与画面
# ===========================================================================
with tab_video:
    _show_flash()
    st.subheader("1. 导入第一视角视频并抽取关键帧（人工标注辅助）")
    st.caption(
        "这里用于按秒抽帧、生成人工标注参考帧（frames_manifest.json），支持旋转/裁剪/缩放。"
        "想要流畅播放并实时记录每家出牌与分析，请到第 0 个标签页“实时模拟（眼镜视角）”使用实时分析大屏。"
    )

    video_file = st.file_uploader(
        "上传视频（眼镜导出视频或普通 MP4/MOV）",
        type=["mp4", "mov", "m4v"],
        key="video_uploader",
    )
    local_video_names = [p.name for p in _local_videos()]
    local_choice = st.selectbox(
        "或直接使用 data/uploads 中已有视频（无需重复上传大文件）",
        ["（不使用）"] + local_video_names,
        key="video_local_choice",
    )
    video_path: Optional[Path] = None
    if video_file is not None:
        video_path = UPLOADS / video_file.name
        data = video_file.getvalue()
        if (not video_path.exists()) or video_path.stat().st_size != len(data):
            video_path.write_bytes(data)
    elif local_choice != "（不使用）":
        video_path = UPLOADS / local_choice

    if video_path is not None:
        st.session_state.video_path = str(video_path)
        st.video(str(video_path))
        try:
            info = _get_video_info_cached(video_path)
            st.write(
                f"时长：{info['duration_seconds']:.1f} 秒（{_format_seconds(info['duration_seconds'])}）｜"
                f"分辨率：{info['width']} × {info['height']}｜"
                f"帧率：{info['fps']:.2f}｜编码：{info['codec'] or '未知'}"
            )
            doc.video.update({
                "path": str(video_path),
                "duration_seconds": info["duration_seconds"],
                "fps": info["fps"],
                "width": info["width"],
                "height": info["height"],
            })
            if st.button("用此视频打开实时分析大屏", key="video_to_realtime_btn"):
                st.session_state["_pending_rt_video"] = video_path.name
                _flash("info", f"已选择视频 {video_path.name}，请切换到第 0 个标签页“实时模拟（眼镜视角）”，点击“开始实时模拟”。")
                st.rerun()
        except Exception as exc:
            st.error(f"视频信息读取失败：{exc}")

    st.markdown("**抽帧参数**")
    c1, c2, c3 = st.columns(3)
    with c1:
        interval = st.number_input("抽帧间隔（秒）", min_value=0.1, max_value=30.0, value=2.0, step=0.5)
    with c2:
        rotation = st.selectbox("顺时针旋转", [0, 90, 180, 270], index=0)
    with c3:
        max_frames_input = st.number_input("最多抽取帧数（0=不限制）", min_value=0, value=0, step=10)

    with st.expander("高级：裁剪与缩放（可选）"):
        cc1, cc2, cc3, cc4 = st.columns(4)
        with cc1:
            crop_x = st.number_input("裁剪 x", min_value=0, value=0, step=10)
        with cc2:
            crop_y = st.number_input("裁剪 y", min_value=0, value=0, step=10)
        with cc3:
            crop_w = st.number_input("裁剪宽 w（0=不裁剪）", min_value=0, value=0, step=10)
        with cc4:
            crop_h = st.number_input("裁剪高 h（0=不裁剪）", min_value=0, value=0, step=10)
        rc1, rc2 = st.columns(2)
        with rc1:
            resize_w = st.number_input("缩放后宽（0=不缩放）", min_value=0, value=0, step=10)
        with rc2:
            resize_h = st.number_input("缩放后高（0=不缩放）", min_value=0, value=0, step=10)

    if st.button("抽取关键帧", type="primary", disabled=video_path is None):
        if video_path is None:
            st.error("请先上传视频。")
        else:
            crop = None
            if crop_w > 0 or crop_h > 0:
                if crop_w <= 0 or crop_h <= 0:
                    st.error("裁剪宽和高必须同时大于 0。")
                    st.stop()
                crop = (int(crop_x), int(crop_y), int(crop_w), int(crop_h))
            resize = None
            if resize_w > 0 or resize_h > 0:
                if resize_w <= 0 or resize_h <= 0:
                    st.error("缩放宽和高必须同时大于 0。")
                    st.stop()
                resize = (int(resize_w), int(resize_h))
            try:
                out_dir = FRAMES / doc.game_id
                result = extract_frames_detailed(
                    video_path,
                    out_dir,
                    interval_seconds=float(interval),
                    max_frames=int(max_frames_input) or None,
                    rotation=int(rotation),
                    crop=crop,
                    resize=resize,
                )
                st.session_state.frame_manifest = result["manifest"]
                st.session_state.frame_paths = [str(p) for p in result["paths"]]
                doc.frame_manifest = result["manifest"]
                doc.video.update({
                    "rotation": int(rotation),
                    "crop": list(crop) if crop else None,
                    "resize": list(resize) if resize else None,
                })
                st.success(
                    f"抽帧完成：{len(result['paths'])} 张，清单已保存到 {result['manifest_path']}"
                )
            except Exception as exc:
                st.error(f"抽帧失败：{exc}")

    manifest = st.session_state.get("frame_manifest")
    if manifest is None and doc.frame_manifest:
        manifest = doc.frame_manifest
        st.session_state.frame_manifest = manifest
    if manifest:
        frames = manifest.get("frames") or []
        st.markdown(f"**已抽取画面（{len(frames)} 张）**")
        if frames:
            labels = [
                f"{i + 1}. {frame.get('timestamp', 0):.3f}s｜帧 {frame.get('frame_index')}｜{frame.get('filename', '')}"
                for i, frame in enumerate(frames)
            ]
            selected_idx = st.selectbox("选择参考帧", options=list(range(len(frames))),
                                        format_func=lambda i: labels[i], key="frame_select")
            frame = frames[selected_idx]
            if Path(str(frame.get("path", ""))).exists():
                st.image(
                    frame["path"],
                    caption=f"参考帧：{frame.get('timestamp', 0):.3f}s（帧 {frame.get('frame_index')}）",
                    width=520,
                )
            else:
                st.warning(f"帧文件不存在：{frame.get('path')}")
            if st.button("设为当前标注帧"):
                st.session_state.ref_frame = frame
                _flash("info", f"已将 {frame.get('timestamp', 0):.3f}s 设为当前标注帧。")
                st.rerun()

            st.markdown("**画面网格（最多显示前 24 张）**")
            cols = st.columns(3)
            for i, item in enumerate(frames[:24]):
                with cols[i % 3]:
                    if Path(str(item.get("path", ""))).exists():
                        st.image(item["path"], caption=f"{item.get('timestamp', 0):.2f}s", **_image_stretch_kwargs())
        else:
            st.info("帧清单为空。")

    if video_path is not None:
        with st.expander("按时间查看单帧（用于暂停后逐帧核对）"):
            inspect_t = st.number_input(
                "读取时间（秒）", min_value=0.0, value=0.0, step=0.1, format="%.3f",
                key="inspect_timestamp",
            )
            if st.button("读取该时刻画面"):
                crop_val = None
                if crop_w > 0 or crop_h > 0:
                    if crop_w <= 0 or crop_h <= 0:
                        st.error("裁剪宽和高必须同时大于 0。")
                        st.stop()
                    crop_val = (int(crop_x), int(crop_y), int(crop_w), int(crop_h))
                resize_val = None
                if resize_w > 0 or resize_h > 0:
                    if resize_w <= 0 or resize_h <= 0:
                        st.error("缩放宽和高必须同时大于 0。")
                        st.stop()
                    resize_val = (int(resize_w), int(resize_h))
                try:
                    frame = read_frame_at_time(
                        video_path, float(inspect_t), rotation=int(rotation),
                        crop=crop_val, resize=resize_val,
                    )
                    inspect_path = FRAMES / doc.game_id / f"inspect_{int(round(float(inspect_t) * 1000)):09d}ms.jpg"
                    save_frame_image(inspect_path, frame)
                    st.image(str(inspect_path), caption=f"读取帧：{float(inspect_t):.3f}s", width=520)
                except Exception as exc:
                    st.error(f"读取单帧失败：{exc}")

# ===========================================================================
# 2. 牌局事件
# ===========================================================================
with tab_events:
    _show_flash()
    st.subheader("2. 人工录入 / 校对牌局事件")
    st.caption(
        "建议按视频时间顺序录入。吃/碰/明杠/暗杠/补杠必须填写完整副露牌张；"
        "未确认事件不会进入牌局状态。"
    )

    doc_rules = doc.effective_rules()
    # 实时模拟页把当前虚拟时间/选中事件带过来（必须在下方控件创建前写入 session_state）
    pending_time = st.session_state.pop("pending_annotation_time", None)
    if pending_time is not None:
        st.session_state["ev_timestamp"] = float(pending_time)
        st.session_state["_applied_ref_id"] = None
    pending_edit_id = st.session_state.pop("pending_edit_event_id", None)
    if pending_edit_id and doc.get_event(pending_edit_id) is not None:
        st.session_state["event_select"] = pending_edit_id
    ref_frame = st.session_state.get("ref_frame")
    if ref_frame:
        st.info(
            f"当前参考帧：{ref_frame.get('timestamp', 0):.3f}s｜帧号 {ref_frame.get('frame_index')}｜"
            f"{ref_frame.get('filename', '')}"
        )
        if st.button("清除参考帧"):
            st.session_state.ref_frame = None
            st.rerun()
        # 参考帧变化时，在表单控件创建前同步时间戳默认值
        ref_id = (ref_frame.get("frame_index"), ref_frame.get("timestamp"))
        if st.session_state.get("_applied_ref_id") != ref_id:
            st.session_state["ev_timestamp"] = float(ref_frame.get("timestamp", 0.0))
            st.session_state["_applied_ref_id"] = ref_id
    if "ev_timestamp" not in st.session_state:
        st.session_state["ev_timestamp"] = 0.0

    with st.form("event_form", clear_on_submit=False):
        f1, f2, f3 = st.columns(3)
        with f1:
            ev_timestamp = st.number_input(
                "视频时间（秒）", min_value=0.0, step=0.5, format="%.3f", key="ev_timestamp"
            )
            ev_player = st.selectbox("玩家位置", PLAYERS, key="ev_player")
        with f2:
            ev_action = st.selectbox(
                "动作", ACTIONS, format_func=lambda a: f"{ACTION_LABELS.get(a, a)}（{a}）",
                key="ev_action",
            )
            tile_options = [NO_TILE] + list(ALL_TILE_NAMES)
            default_tile_idx = tile_options.index("1万") if "1万" in tile_options else 0
            ev_tile_choice = st.selectbox("关键牌 / 被鸣牌（tile）", tile_options,
                                          index=default_tile_idx, key="ev_tile")
        with f3:
            ev_from_choice = st.selectbox("来源玩家（吃碰杠/点炮时）", [NO_PLAYER] + list(PLAYERS),
                                          key="ev_from")
            ev_confidence = st.slider("置信度", 0.0, 1.0, 1.0, 0.05, key="ev_conf")
            ev_confirmed = st.checkbox("已人工确认（未确认不进入状态）", value=True, key="ev_confirmed")

        ev_tiles_selected = st.multiselect(
            "完整副露牌张（吃/碰/杠时选择全部牌；碰/杠可留空自动按关键牌补齐）",
            options=list(ALL_TILE_NAMES),
            key="ev_tiles",
        )
        ev_note = st.text_input("备注 / 画面说明", key="ev_note")
        submitted = st.form_submit_button("校验并添加事件", type="primary")

    if submitted:
        tile_value = None if ev_tile_choice == NO_TILE else ev_tile_choice
        from_value = None if ev_from_choice == NO_PLAYER else ev_from_choice
        tiles_value: list[str] = list(ev_tiles_selected)
        if ev_action in MELD_ACTIONS and not tiles_value and tile_value is not None:
            if ev_action == "peng":
                tiles_value = [tile_value] * 3
            elif ev_action in ("ming_gang", "an_gang", "bu_gang", "gang"):
                tiles_value = [tile_value] * 4
        frame_for_event = None
        if ref_frame and abs(float(ev_timestamp) - float(ref_frame.get("timestamp", -1.0))) < 1e-6:
            frame_for_event = ref_frame
        try:
            event = build_manual_event(
                player=ev_player,
                action=ev_action,
                timestamp=float(ev_timestamp),
                tile=tile_value,
                tiles=tiles_value if ev_action in MELD_ACTIONS else None,
                from_player=from_value,
                confidence=float(ev_confidence),
                confirmed=bool(ev_confirmed),
                note=ev_note,
                frame=frame_for_event,
            )
        except ValueError as exc:
            st.error(f"事件格式错误：{exc}")
        else:
            check = check_event_draft(event, doc_rules)
            if not check["ok"]:
                for err in check["errors"]:
                    st.error(err)
            else:
                try:
                    doc.add_event(event)
                except ValueError as exc:
                    st.error(f"添加失败：{exc}")
                else:
                    st.session_state.prediction = None
                    message = f"事件已添加：{event.describe()}"
                    if check["warnings"]:
                        message += "；提醒：" + "；".join(check["warnings"])
                        _flash("warning", message)
                    else:
                        _flash("success", message)
                    st.rerun()

    # ------------------------------------------------------------------ 事件列表与纠错
    st.divider()
    st.markdown(f"**事件时间线（共 {len(doc.events)} 条）**")
    if doc.events:
        rows = []
        for event in doc.events:
            rows.append({
                "seq": event.seq,
                "时间(s)": event.timestamp,
                "玩家": event.player,
                "动作": event.action_label,
                "关键牌": event.tile or "",
                "完整牌张": format_tiles(event.tiles) if event.tiles else "",
                "来源": event.from_player or "",
                "置信度": event.confidence,
                "已确认": event.confirmed,
                "来源类型": event.source,
                "帧号": event.frame_index,
                "备注": event.note,
            })
        st.dataframe(pd.DataFrame(rows), **_stretch_kwargs(), hide_index=True)

        event_ids = [e.event_id for e in doc.events]
        selected_id = st.selectbox(
            "选择事件进行纠错",
            options=event_ids,
            format_func=lambda eid: _format_event_option(doc.get_event(eid)) if doc.get_event(eid) else eid,
            key="event_select",
        )
        selected_event = doc.get_event(selected_id) if selected_id else None
        if selected_event is not None:
            with st.expander("纠错编辑选中事件（保存后立即重算后续状态并记入纠错日志）", expanded=False):
                eid = selected_event.event_id
                e1, e2, e3 = st.columns(3)
                with e1:
                    edit_ts = st.number_input(
                        "时间（秒）", min_value=0.0, value=float(selected_event.timestamp),
                        step=0.5, format="%.3f", key=f"edit_ts_{eid}",
                    )
                    edit_player = st.selectbox(
                        "玩家", PLAYERS, index=PLAYERS.index(selected_event.player),
                        key=f"edit_player_{eid}",
                    )
                with e2:
                    edit_action = st.selectbox(
                        "动作", ACTIONS, index=ACTIONS.index(selected_event.action),
                        format_func=lambda a: f"{ACTION_LABELS.get(a, a)}（{a}）",
                        key=f"edit_action_{eid}",
                    )
                    edit_tile_options = [NO_TILE] + list(ALL_TILE_NAMES)
                    edit_tile_default = (
                        edit_tile_options.index(selected_event.tile)
                        if selected_event.tile in edit_tile_options else 0
                    )
                    edit_tile_choice = st.selectbox(
                        "关键牌 / 被鸣牌", edit_tile_options, index=edit_tile_default,
                        key=f"edit_tile_{eid}",
                    )
                with e3:
                    edit_from_options = [NO_PLAYER] + list(PLAYERS)
                    edit_from_default = (
                        edit_from_options.index(selected_event.from_player)
                        if selected_event.from_player in edit_from_options else 0
                    )
                    edit_from_choice = st.selectbox(
                        "来源玩家", edit_from_options, index=edit_from_default,
                        key=f"edit_from_{eid}",
                    )
                    edit_conf = st.slider(
                        "置信度", 0.0, 1.0, float(selected_event.confidence), 0.05,
                        key=f"edit_conf_{eid}",
                    )
                    edit_confirmed = st.checkbox(
                        "已人工确认", value=bool(selected_event.confirmed),
                        key=f"edit_confirmed_{eid}",
                    )
                edit_tiles = st.multiselect(
                    "完整副露牌张（吃/碰/杠时选择全部牌；碰/杠可留空自动补齐）",
                    options=list(ALL_TILE_NAMES),
                    default=[t for t in selected_event.tiles if t in ALL_TILE_NAMES],
                    key=f"edit_tiles_{eid}",
                )
                edit_note = st.text_input(
                    "备注", value=selected_event.note, key=f"edit_note_{eid}",
                )
                edit_reason = st.text_input(
                    "纠错原因（例如：画面看错 / 漏记碰牌 / 识别置信度低）",
                    key=f"edit_reason_{eid}",
                )
                if st.button("保存纠错", key=f"save_edit_{eid}"):
                    tile_value = None if edit_tile_choice == NO_TILE else edit_tile_choice
                    from_value = None if edit_from_choice == NO_PLAYER else edit_from_choice
                    tiles_value = list(edit_tiles)
                    if edit_action in MELD_ACTIONS and not tiles_value and tile_value is not None:
                        if edit_action == "peng":
                            tiles_value = [tile_value] * 3
                        elif edit_action in ("ming_gang", "an_gang", "bu_gang", "gang"):
                            tiles_value = [tile_value] * 4
                    if edit_action not in MELD_ACTIONS:
                        tiles_value = [tile_value] if tile_value is not None else []
                    changes = {
                        "timestamp": float(edit_ts),
                        "player": edit_player,
                        "action": edit_action,
                        "tile": tile_value,
                        "tiles": tiles_value,
                        "from_player": from_value,
                        "confidence": float(edit_conf),
                        "confirmed": bool(edit_confirmed),
                        "note": edit_note,
                    }
                    try:
                        candidate = selected_event.with_updates(**changes)
                    except ValueError as exc:
                        st.error(f"纠错后事件格式错误：{exc}")
                    else:
                        if candidate.to_dict() == selected_event.to_dict():
                            st.info("没有检测到修改。")
                        else:
                            errs = validate_event_errors(candidate, doc_rules)
                            if errs:
                                for err in errs:
                                    st.error(err)
                            else:
                                doc.correct_event(selected_id, reason=edit_reason, **changes)
                                st.session_state.prediction = None
                                st.session_state["rt_prediction"] = None
                                _flash("success", f"事件 {selected_id} 已纠错并记入纠错日志。")
                                st.rerun()

        b1, b2, b3, b4 = st.columns(4)
        with b1:
            if st.button("确认选中事件", disabled=selected_event is None):
                if selected_event is not None:
                    doc.update_event(selected_id, confirmed=True)
                    st.session_state.prediction = None
                    _flash("success", f"事件 {selected_id} 已确认。")
                    st.rerun()
        with b2:
            if st.button("取消确认选中事件", disabled=selected_event is None):
                if selected_event is not None:
                    doc.update_event(selected_id, confirmed=False)
                    st.session_state.prediction = None
                    _flash("warning", f"事件 {selected_id} 已改为待确认，不再进入牌局状态。")
                    st.rerun()
        with b3:
            if st.button("删除选中事件", disabled=selected_event is None):
                if selected_event is not None:
                    doc.delete_event(selected_id, reason="界面删除")
                    st.session_state.prediction = None
                    st.session_state["rt_prediction"] = None
                    _flash("info", f"事件 {selected_id} 已删除并记入纠错日志。")
                    st.rerun()
        with b4:
            if st.button("撤销最近录入"):
                removed = doc.undo_last_added()
                if removed is None:
                    _flash("info", "当前没有可撤销的事件。")
                else:
                    doc.record_correction(removed.event_id, removed, None, reason="撤销最近录入")
                    st.session_state.prediction = None
                    st.session_state["rt_prediction"] = None
                    _flash("info", f"已撤销事件 {removed.event_id}（{removed.describe()}）。")
                st.rerun()

        # 逐条校验结果
        all_errors: list[str] = []
        all_warnings: list[str] = []
        for event in doc.events:
            for err in validate_event_errors(event, doc_rules):
                all_errors.append(f"{event.event_id}：{err}")
            for warn in event_warnings(event, doc_rules):
                all_warnings.append(f"{event.event_id}：{warn}")
        if all_errors:
            with st.expander(f"事件校验错误（{len(all_errors)} 条）", expanded=True):
                for item in all_errors:
                    st.error(item)
        if all_warnings:
            with st.expander(f"事件提醒（{len(all_warnings)} 条）"):
                for item in all_warnings[:50]:
                    st.warning(item)

        if doc.corrections:
            with st.expander(f"纠错记录（{len(doc.corrections)} 条，可用于后续模型重训）", expanded=False):
                corr_rows = []
                for record in doc.corrections[-50:]:
                    corr_rows.append({
                        "时间": record.get("created_at", ""),
                        "动作": "修改" if record.get("action") == "update" else "删除",
                        "原事件": _brief_event_dict(record.get("before")),
                        "新事件": _brief_event_dict(record.get("after")),
                        "原因": record.get("reason", ""),
                        "帧号": record.get("frame_index"),
                    })
                st.dataframe(pd.DataFrame(corr_rows), hide_index=True, **_stretch_kwargs())

        with st.expander("清空全部事件（危险操作，需勾选确认）"):
            confirm_clear = st.checkbox("我确认清空当前牌局的全部事件", key="confirm_clear")
            if st.button("清空全部事件", disabled=not confirm_clear):
                doc.events.clear()
                st.session_state.prediction = None
                _flash("warning", "已清空全部事件。")
                st.rerun()

        st.markdown("**保存与导出**")
        s1, s2, s3 = st.columns(3)
        with s1:
            if st.button("保存到 data/games/"):
                path = doc.save(GAMES / f"{doc.game_id}.json")
                _flash("success", f"牌局已保存：{path}")
                st.rerun()
        with s2:
            st.download_button(
                "导出标准牌局 JSON",
                data=(doc.to_json() + "\n").encode("utf-8"),
                file_name=f"{doc.game_id}.json",
                mime="application/json",
            )
        with s3:
            st.download_button(
                "导出事件 CSV",
                data=doc.to_csv_bytes(with_bom=True),
                file_name=f"{doc.game_id}_events.csv",
                mime="text/csv",
            )
    else:
        st.info("还没有事件。可以在上方表单手工录入，或在左侧载入示例牌局。")

# ===========================================================================
# 3. 牌池与概率基线
# ===========================================================================
with tab_analysis:
    _show_flash()
    st.subheader("3. 公开牌局状态与剩余牌池")
    try:
        diag = doc.diagnostics()
    except Exception as exc:
        st.error(f"牌局状态回放失败：{exc}")
        st.stop()
    state = diag["state"]
    errors = diag["errors"]
    report = diag["conservation"]

    if errors:
        st.error("牌局校验存在问题，以下状态仅供排查：")
        for item in errors[:20]:
            st.write(f"- {item}")
    if diag["state_warnings"]:
        with st.expander(f"状态机提醒（{len(diag['state_warnings'])} 条）", expanded=not report["ok"]):
            for item in diag["state_warnings"][:50]:
                st.warning(item)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("已应用事件", f"{len(state.applied_event_ids)} / {len(doc.events)}")
    m2.metric("牌墙剩余", str(state.wall_remaining))
    m3.metric("守恒校验", "通过" if report["ok"] else "失败")
    m4.metric("牌局状态", "已结束" if state.status == "finished" else "进行中")
    if state.result:
        result = state.result
        from_text = f"，放炮者：{result.get('from_player')}" if result.get("from_player") else ""
        st.success(
            f"结果：{result.get('winner')} 以 {ACTION_LABELS.get(result.get('type'), result.get('type'))} "
            f"胡 {result.get('tile')}{from_text}"
        )
    if not report["ok"]:
        st.warning(
            f"守恒报告：牌墙={report['wall_remaining']}，暗手={report['hand_counts']}，"
            f"超限牌={report['tile_overflows']}，负手牌={report['hand_negative']}，"
            f"手牌超上限={report['hand_over']}。请检查是否漏记/错记事件。"
        )

    st.markdown("**四家公开状态**")
    player_rows = []
    for player in state.players:
        player_rows.append({
            "玩家": player,
            "暗手张数": state.hand_counts[player],
            "牌河": " ".join(state.discards[player]) or "（空）",
            "副露": "；".join(_meld_text(m) for m in state.melds[player]) or "（无）",
            "花牌": " ".join(state.flowers[player]) or "（无）",
        })
    st.dataframe(pd.DataFrame(player_rows), **_stretch_kwargs(), hide_index=True)

    st.markdown("**剩余牌统计**")
    try:
        counts = remaining_tile_counts(state.identified_tiles, doc_rules)
        doc_rule_set = RuleSet(doc_rules)
        remaining_rows = [{"牌": tile, "已识别": doc_rule_set.copies_of(tile) - n, "剩余（含暗手与牌墙）": n}
                          for tile, n in counts.items()]
        remaining_df = pd.DataFrame(remaining_rows)
        st.dataframe(remaining_df, **_stretch_kwargs(), hide_index=True)
    except MahjongError as exc:
        st.error(f"剩余牌统计失败：{exc}")

    with st.expander("状态快照（JSON）"):
        st.json(state.snapshot())

    # ------------------------------------------------------------------ 概率基线
    st.divider()
    st.subheader("4. 对手隐藏手牌概率基线（均匀蒙特卡洛）")
    st.warning(
        "这是均匀随机基线：只利用公开牌张、暗手张数与牌墙约束，不含玩家行为模型，"
        "未用真实牌局校准（calibrated=false）。它不能解释为“看穿对手手牌”，也不应直接用于实战决策。"
    )
    own_text = st.text_input(
        "观察者（我）当前暗手牌（可选，用空格/逗号分隔，例如：1万 2万 3万 东风）",
        value="",
        key="own_hand_text",
        help="填入自己当前暗手牌后，会从未知牌池中精确扣除，减少基线偏差。",
    )
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        info_set = st.selectbox(
            "信息视角",
            ["system", "public"],
            format_func=lambda x: "system（含已录入暗杠牌面）" if x == "system" else "public（仅公开牌张）",
            key="info_set",
        )
    with p2:
        n_samples = st.slider("采样次数", 100, 5000, 500, 100, key="mc_samples")
    with p3:
        seed = st.number_input("随机种子", min_value=0, value=7, step=1, key="mc_seed")
    with p4:
        run_prediction = st.button("运行概率基线", type="primary")

    if run_prediction:
        try:
            own_hand = _parse_own_hand(own_text, doc_rules)
            request = InferenceRequest.from_state(
                state, doc_rules, own_hand=own_hand or None, seed=int(seed), information_set=info_set
            )
            predictor = UniformMonteCarloPredictor(n_samples=int(n_samples), seed=int(seed))
            st.session_state.prediction = predictor.predict(request)
        except Exception as exc:
            st.error(f"概率基线运行失败：{exc}")
            st.session_state.prediction = None

    prediction = st.session_state.get("prediction")
    if prediction is not None:
        st.write(
            f"方法：`{prediction.method}`｜calibrated：`{prediction.calibrated}`｜"
            f"样本数：{prediction.n_samples}｜牌墙：{prediction.wall_remaining}"
        )
        if prediction.warnings:
            for item in prediction.warnings:
                st.warning(item)
        with st.expander("计算假设（必读）", expanded=True):
            for item in prediction.assumptions:
                st.write(f"- {item}")
        for player, beliefs in prediction.opponents.items():
            top_rows = [
                {
                    "牌": tile,
                    "P(至少持有1张)": round(belief.p_present, 4),
                    "P(不持有)": round(belief.p_none, 4),
                    "期望张数": round(belief.expected_count, 4),
                }
                for tile, belief in prediction.top_tiles(player, n=10)
            ]
            st.markdown(f"**{player}**（按 P(至少持有1张) 前 10）")
            st.dataframe(pd.DataFrame(top_rows), **_stretch_kwargs(), hide_index=True)

# ===========================================================================
# 4. 项目说明
# ===========================================================================
with tab_help:
    st.subheader("当前实现边界")
    st.markdown("""
**已实现并经过测试**
- 实时分析大屏：本地 HTTP 服务常驻解码 + MJPEG 推流，浏览器内流畅播放视频片段；播放时按虚拟时间实时记录四家出牌、牌河、副露、暗手张数与当前行动方，并给出启发式分析（牌河分布、缺门花色、听牌风险提示、危险牌提示），支持暂停/拖动/倍速与出牌记录 CSV/JSON 导出。
- 模拟推演（演示）：按真实 136 张牌池与轮转规则自动模拟四家摸/打/碰/暗杠，时间轴铺满所选片段；所有数据明确标注为模拟推演，不是真实识牌结果。
- 牌张模型：基础 34 种 + 可选 8 张花牌，支持 136 / 144 牌池。
- 规则配置：结构化 `hainan_rules.json`，区分工作假设与待核实项，18 项规则核实清单。
- 事件模型：摸、打、吃、碰、明杠、暗杠、补杠、补花、胡、自摸、点炮、过、未知；完整副露牌张、来源玩家、帧号/帧路径/bbox、置信度、确认状态。
- 状态机：四家暗手张数、牌河（被鸣牌自动移除）、公开副露、暗杠、花牌、牌墙、轮次、结果；牌张守恒报告。
- 实时模拟回放（虚拟时钟）：播放/暂停/步进/跳转/速度；按时间切片重放；未来事件隐藏；纠错留痕与后续状态重算。
- 标准牌局 JSON（`mahjong_game/v1`）读写、CSV 导出、命令行校验与统计。
- 视频抽帧：按秒抽帧、旋转/裁剪/缩放、时间戳、帧清单。
- 视觉接口：`VisionRecognizer`、`TemporalEventStabilizer` 多帧确认、低置信度隔离、候选事件人工确认。
- 概率接口：`HiddenHandPredictor`、`BehaviorModel`、`RiskAnalyzer` 抽象接口与均匀蒙特卡洛基线（明确未校准）。

**尚未实现**
- 自动牌面检测/分类模型训练与推理（YOLO/ONNX 等）：当前“实时分析大屏”的默认出牌记录与分析是模拟推演演示数据，不是从视频画面真实识别的牌。
- 自动座位识别、动作识别、手部遮挡处理。
- 完整海南麻将胡牌判定、番型与计分规则引擎。
- 行为模型、贝叶斯/粒子滤波、听牌概率与出牌风险分析（当前只有接口、均匀基线与启发式提示）。
- 手机实时版与智能眼镜 HUD。
- 真实牌局回测与概率校准（Brier Score 等评估流程）。
""")

    st.subheader("规则待确认项")
    st.caption("以下内容均未核实；系统不会把待确认规则当作已确认事实。")
    try:
        doc_rule_set = RuleSet(doc_rules)
        st.write(
            f"规则：{doc_rule_set.name}｜状态：{doc_rule_set.verification_status}｜"
            f"牌池：{doc_rule_set.total_tiles} 张（{doc_rule_set.tile_set_id}）｜"
            f"待确认字段：{len(doc_rule_set.pending_items())} 项"
        )
        pending_questions = doc_rule_set.pending_questions()
        if pending_questions:
            st.dataframe(pd.DataFrame(pending_questions), **_stretch_kwargs(), hide_index=True)
        warnings = config_warnings(doc_rules)
        if warnings:
            for item in warnings:
                st.warning(item)
    except Exception as exc:
        st.error(f"规则配置读取失败：{exc}")

    st.subheader("人工标注检查清单")
    for item in annotation_checklist():
        st.write(f"- {item}")

    st.subheader("隐私与使用边界")
    st.markdown("""
- 仅在所有参与者知情同意的训练/复盘场景中采集视频与行为数据。
- 不秘密采集他人面部或心理信息；不把表情直接解释为手牌或牌型事实。
- 行为特征只能作为弱证据，不能替代牌局规则和公开牌张信息。
- 概率输出必须附带假设与不确定性说明；没有真实标签时不得宣称预测准确率。
""")
    st.caption("Mahjong AI v1.3 · 实时分析大屏（模拟推演）+ 离线复盘与接口基础设施")
