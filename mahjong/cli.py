# -*- coding: utf-8 -*-
"""Mahjong AI 命令行工具。

常用命令（在项目根目录执行）：
    python -m mahjong.cli info
    python -m mahjong.cli demo --out data/samples/demo_game.json
    python -m mahjong.cli validate --game data/samples/demo_game.json
    python -m mahjong.cli stats --game data/samples/demo_game.json
    python -m mahjong.cli predict --game data/samples/demo_game.json --own-hand "1万 2万 ..."
    python -m mahjong.cli extract --video data/uploads/demo.mp4 --out data/frames/demo --interval 2
    python -m mahjong.cli export-csv --game data/samples/demo_game.json --out data/samples/demo_events.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

from .errors import MahjongError
from .game_io import GameDocument
from .logging_config import setup_logging
from .rules import RuleSet, config_warnings, load_rules
from .tiles import parse_tiles, sort_tiles

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RULES = PROJECT_ROOT / "config" / "hainan_rules.json"


def _print_json(data: object) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _split_tiles(text: Optional[str]) -> list[str]:
    """把 "1万 2万, 东风" 这类输入拆分为牌名列表。"""
    if not text:
        return []
    normalized = text.replace("，", " ").replace(",", " ").replace("、", " ").replace("\n", " ")
    tokens = [token for token in normalized.split() if token]
    return parse_tiles(tokens)


def _parse_int_pair(text: str, name: str) -> tuple[int, int]:
    parts = text.replace("，", ",").split(",")
    if len(parts) != 2:
        raise ValueError(f"{name} 格式应为 w,h，例如 1280,720")
    return int(parts[0]), int(parts[1])


def _parse_crop(text: Optional[str]) -> Optional[tuple[int, int, int, int]]:
    if not text:
        return None
    parts = text.replace("，", ",").split(",")
    if len(parts) != 4:
        raise ValueError("crop 格式应为 x,y,w,h，例如 0,0,1280,720")
    return tuple(int(v) for v in parts)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# 子命令实现
# ---------------------------------------------------------------------------

def cmd_info(args: argparse.Namespace) -> int:
    config = load_rules(args.rules)
    summary = RuleSet(config).summary()
    print("规则状态摘要：")
    _print_json(summary)
    warnings = config_warnings(config)
    if warnings:
        print("\n提醒：")
        for item in warnings:
            print(f"- {item}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from .demo import build_demo_document

    doc = build_demo_document(args.rules)
    out = Path(args.out)
    doc.save(out)
    summary = doc.summary()
    print(f"示例牌局已保存：{out}")
    print("摘要：")
    _print_json(summary)
    errors = doc.validate()
    if errors:
        print("校验失败：", file=sys.stderr)
        for err in errors:
            print(f"- {err}", file=sys.stderr)
        return 1
    print("校验结果：通过（规则结构、事件校验、牌张数量守恒均通过）")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    doc = GameDocument.load(args.game)
    diag = doc.diagnostics()
    errors = diag["errors"]
    if args.json:
        _print_json({
            "game_id": doc.game_id,
            "errors": errors,
            "summary": doc.summary(),
            "conservation": diag["conservation"],
            "state_warnings": diag["state_warnings"],
            "state": diag["state_snapshot"],
        })
    else:
        if errors:
            print("校验失败：")
            for err in errors:
                print(f"- {err}")
        else:
            print("校验通过：规则结构、事件校验、牌张数量守恒均通过。")
        report = diag["conservation"]
        print(
            f"牌张守恒：{'通过' if report['ok'] else '失败'}｜"
            f"总牌数={report['total_tiles']}，已定位={report['accounted_tiles']}，"
            f"牌墙={report['wall_remaining']}，暗手={report['hand_counts']}"
        )
        if diag["state_warnings"]:
            print(f"状态机提醒（{len(diag['state_warnings'])} 条）：")
            for item in diag["state_warnings"][:20]:
                print(f"- {item}")
            if len(diag["state_warnings"]) > 20:
                print(f"- ... 其余 {len(diag['state_warnings']) - 20} 条省略")
    return 1 if errors else 0


def cmd_stats(args: argparse.Namespace) -> int:
    from .inference import remaining_tile_counts

    doc = GameDocument.load(args.game)
    diag = doc.diagnostics()
    state = diag["state"]
    print(f"牌局 ID：{doc.game_id}")
    print(f"规则：{doc.rules_id}（{doc.rules_snapshot.get('name', '')}）")
    print(f"事件：总数 {len(doc.events)}，已应用 {len(state.applied_event_ids)}，"
          f"未确认跳过 {state.skipped_unconfirmed}")
    print(f"状态：{state.status}，当前行动方：{state.current_player}，牌墙剩余：{state.wall_remaining}")
    if state.result:
        print(f"结果：{state.result}")
    print("四家暗手张数：" + "，".join(f"{p}={n}" for p, n in state.hand_counts.items()))
    for player in state.players:
        river = " ".join(state.discards[player]) or "（空）"
        flowers = " ".join(state.flowers[player]) or "（无）"
        print(f"- {player}：牌河[{river}]；花牌[{flowers}]")
        for meld in state.melds[player]:
            concealed = "（暗杠，不公开）" if meld.get("concealed") else ""
            source = f"，来自{meld.get('from_player')}" if meld.get("from_player") else ""
            print(f"    副露：{meld['type']} {sort_tiles(meld['tiles'])}{concealed}{source}")
    report = diag["conservation"]
    print(
        f"守恒报告：{'通过' if report['ok'] else '失败'}｜牌墙={report['wall_remaining']}，"
        f"牌河={report['river_total']}，副露={report['meld_total']}，花牌={report['flower_total']}，"
        f"超限={report['tile_overflows']}"
    )
    if diag["state_warnings"]:
        print(f"状态机提醒（{len(diag['state_warnings'])} 条）：")
        for item in diag["state_warnings"][:20]:
            print(f"- {item}")
    try:
        counts = remaining_tile_counts(state.identified_tiles, doc.rules_snapshot)
        remaining = [f"{tile}×{n}" for tile, n in counts.items() if n > 0]
        print("按已识别牌张扣除后的剩余牌（含四家暗手与牌墙）：")
        print("  " + " ".join(remaining))
    except MahjongError as exc:
        print(f"剩余牌统计失败：{exc}")
    return 1 if diag["errors"] else 0


def cmd_predict(args: argparse.Namespace) -> int:
    from .probability import InferenceRequest, UniformMonteCarloPredictor

    doc = GameDocument.load(args.game)
    rules = doc.effective_rules()
    state = doc.replay_state()
    own_hand = _split_tiles(args.own_hand)
    request = InferenceRequest.from_state(
        state, rules, own_hand=own_hand or None, seed=args.seed,
        information_set=args.information_set,
    )
    predictor = UniformMonteCarloPredictor(n_samples=args.samples, seed=args.seed)
    prediction = predictor.predict(request)
    print(f"方法：{prediction.method}｜calibrated={prediction.calibrated}｜样本数={prediction.n_samples}｜"
          f"牌墙={prediction.wall_remaining}")
    print("假设：")
    for item in prediction.assumptions:
        print(f"- {item}")
    if prediction.warnings:
        print("提醒：")
        for item in prediction.warnings:
            print(f"- {item}")
    print("对手持牌边际概率（仅组合约束基线，不是真实持牌结论）：")
    for player in prediction.opponents:
        top = prediction.top_tiles(player, n=args.top)
        text = "，".join(
            f"{tile} P(持有≥1)={belief.p_present:.3f} E[张数]={belief.expected_count:.3f}"
            for tile, belief in top
        )
        print(f"- {player}：{text}")
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    from .video import extract_frames_detailed

    result = extract_frames_detailed(
        args.video,
        args.out,
        interval_seconds=args.interval,
        max_frames=args.max_frames,
        rotation=args.rotate,
        crop=_parse_crop(args.crop),
        resize=_parse_int_pair(args.resize, "resize") if args.resize else None,
        save_manifest=not args.no_manifest,
    )
    print(f"抽帧完成：{len(result['paths'])} 张 -> {args.out}")
    print(f"视频信息：{result['video_info']}")
    if result["manifest_path"]:
        print(f"帧清单：{result['manifest_path']}")
    return 0


def cmd_export_csv(args: argparse.Namespace) -> int:
    doc = GameDocument.load(args.game)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(doc.to_csv_bytes(with_bom=True))
    print(f"已导出 CSV：{out}（{len(doc.events)} 条事件）")
    return 0


# ---------------------------------------------------------------------------
# 参数解析
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m mahjong.cli",
        description="Mahjong AI 离线复盘工具（规则状态/示例牌局/校验/统计/概率基线/抽帧）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="查看规则配置状态与待确认项")
    p_info.add_argument("--rules", default=str(DEFAULT_RULES), help="规则 JSON 路径")
    p_info.set_defaults(func=cmd_info)

    p_demo = sub.add_parser("demo", help="生成合成示例牌局 JSON")
    p_demo.add_argument("--out", default=str(PROJECT_ROOT / "data" / "samples" / "demo_game.json"))
    p_demo.add_argument("--rules", default=str(DEFAULT_RULES))
    p_demo.set_defaults(func=cmd_demo)

    p_validate = sub.add_parser("validate", help="校验标准牌局 JSON")
    p_validate.add_argument("--game", required=True)
    p_validate.add_argument("--json", action="store_true", help="以 JSON 输出完整诊断")
    p_validate.set_defaults(func=cmd_validate)

    p_stats = sub.add_parser("stats", help="打印牌局状态、牌河、副露与守恒报告")
    p_stats.add_argument("--game", required=True)
    p_stats.set_defaults(func=cmd_stats)

    p_predict = sub.add_parser("predict", help="运行均匀蒙特卡洛基线并输出对手持牌边际概率")
    p_predict.add_argument("--game", required=True)
    p_predict.add_argument("--own-hand", default="", help="观察者暗手牌，例如 \"1万 2万 3万\"")
    p_predict.add_argument("--samples", type=int, default=1000)
    p_predict.add_argument("--seed", type=int, default=7)
    p_predict.add_argument("--top", type=int, default=8)
    p_predict.add_argument("--information-set", choices=["system", "public"], default="system")
    p_predict.set_defaults(func=cmd_predict)

    p_extract = sub.add_parser("extract", help="从视频按时间间隔抽帧并生成清单")
    p_extract.add_argument("--video", required=True)
    p_extract.add_argument("--out", required=True)
    p_extract.add_argument("--interval", type=float, default=2.0)
    p_extract.add_argument("--max-frames", type=int, default=None)
    p_extract.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270])
    p_extract.add_argument("--crop", default=None, help="x,y,w,h")
    p_extract.add_argument("--resize", default=None, help="w,h")
    p_extract.add_argument("--no-manifest", action="store_true")
    p_extract.set_defaults(func=cmd_extract)

    p_csv = sub.add_parser("export-csv", help="把标准牌局事件导出为 CSV")
    p_csv.add_argument("--game", required=True)
    p_csv.add_argument("--out", required=True)
    p_csv.set_defaults(func=cmd_export_csv)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    setup_logging(os.environ.get("MAHJONG_LOG_LEVEL", "WARNING"))
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (MahjongError, ValueError, RuntimeError, OSError, KeyError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
