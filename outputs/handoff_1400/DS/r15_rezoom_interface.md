# DS 第十五轮：中央河牌二次识别线（裁剪放大 + 多帧投票）接口冻结文档 v1

- 轮次：DS R15（并行上屏线，用户令）
- 冻结声明：本文档为接口冻结版 v1。**接口一经冻结，后续轮次只加不改**；变更须新版本文件并声明 supersedes。
- 基于版本：f65e5aa（工作区）。GT 定版 sha16=`7e876951792313d2`（引用注 sha）。
- 治理目标：感知错牌名（**7条≠7筒**、**1筒→1万** 类）——检测/分类在整帧 640 宽输入下对小牌分辨率不足；
  中央河牌裁剪放大后二次识别 + 多帧投票，用更高输入分辨率提识别率。**别名表明确排除的感知错不属别名救，
  本线是感知侧（上游）补救。**

---

## 1. 接口定义（冻结）

模块：`mahjong/rezoom_vote.py`（新增，DS 独占面；不进现有识别主链热路径）。

### 1.1 输入

```python
RezoomInput = {
    "frame": np.ndarray,        # BGR 整帧（任意分辨率，模块内部按需裁剪）
    "box": [x1, y1, x2, y2],    # 中央区检测框（原图像素坐标，河牌候选行 box 原样透传）
    "t": float,                 # 帧时间戳（秒，用于投票史时间窗）
    "row_key": str,             # 行身份键（生产轨迹 row_id / 离线 t+box 量化键），投票史挂此键
}
```

### 1.2 输出

```python
RezoomResult = {
    "row_key": str,       # 原样透传
    "tile": str,          # 投票后牌名（TILE_NAMES 域；无有效票 = 原样返回输入牌名）
    "conf": float,        # 投票后置信（投票加权；无有效票 = 1.0 占位语义见 §3）
    "n_votes": int,       # 本行累计有效票数
    "vote_hist": list,    # 投票史 [{"t": float, "tile": str, "conf": float}, ...]（时间升序，仅最近 VOTE_HIST_MAX 条）
    "changed": bool,      # 本次二次识别是否推翻/维持了输入牌名（True=二次识别有效参与）
    "source": "rezoom_vote_v1",   # 固定来源标记（验收画面/对账用）
}
```

### 1.3 公共 API（冻结签名）

```python
class CentralRezoomVoter:
    def __init__(self, *, zoom=2.0, vote_win_s=2.0, vote_hist_max=12,
                 min_conf=0.30, agree_need=2) -> None: ...
    def update(self, frame, box, t, row_key, prior_tile="", prior_conf=0.0) -> dict: ...
    def history(self, row_key) -> list: ...          # 只读：返回该行投票史副本
    def forget_before(self, t_keep: float) -> int:   # 时间窗清理：丢 t < t_keep-vote_win_s 的票，返回删除数
```

- 纯函数式公共入口（无状态、单帧直判，验收画面/单测用）：

```python
def rezoom_classify_once(engine, frame, box, *, zoom=2.0) -> tuple[str, float]: ...
```

## 2. 开关（默认关）

| 开关 | 默认 | 语义 |
|---|---|---|
| `MAHJONG_CENTRAL_REZOOM` | `"0"` | 总开关：`"1"` 才允许消费侧（live_server/离线重放）挂二次识别；默认关=生产链路逐字节等价 |
| `MAHJONG_REZOOM_DEBUG_VIEW` | `"0"` | 验收画面：`"1"` 时 live_server 在 /diag 输出 `rezoom_*` 字段（仅字段附加，不改判定） |

- flags.py 登记：仅追加两行 `FLAG_DEFAULTS` 键值（Edit 合并不覆盖他线在途行）。
- 字节等价义务：开关默认关时，`analyze_frame` 返回 dict 键集合与值逐字节一致（含 API 面：
  `/api/*` 响应 JSON 无新键）；`describe_flags()` 新增两键属 flags 注册表面（预期并报，不属违规）。

## 3. 判据预声明（先于实跑，冻结）

离线量化（任务⑤执行，dense_100_145 / dense_40_100 两段 + 扩段 60-100 / 145-160）：

- **主判据：中央河牌识别率（前后对照）**
  - 口径：对定版 GT（sha16=`7e876951792313d2`）每条我打/非我打事件的牌名，在 |Δt|≤1.0s 缓存窗内
    取该牌的检测行（zone 不限，事件级至多计 1），判"识别对" = 行牌名与 GT 牌名别名归一后一致
    （别名表 r13_alias_table.json 16 变体）。
  - 前口径（off）：缓存行原 tile。
  - 后口径（on）：同缓存行经 `CentralRezoomVoter.update` 投票后 tile（喂法：该行 box 在 ±0.45s
    内逐帧重喂，票窗 2.0s——离线重放可回看，在线靠轨迹 row_key 挂票史）。
  - **产出数**：off 识别率 / on 识别率 / 差值（百分点）/ 各段样本数 n。
  - **denom 小样本声明义务**：GT 两段我打事件 2+3=5 个、扩段后亦个位数——n≪60 不构成指标级结论，
    只作方向证据；任何引用须带 n 与 sha16。
- **不判据项（冻结）**：c''' 首现延迟维持候选不立生产判据（R14 结论延续）；本线不改
  form_1v1、不改 TILE_CHECK 阈值、不改区域锁定。
- **达标语义（不预设结论）**：on−off≥0 即方向成立；感知错对（7条→7筒、1筒→1万、1筒→1万 类）
  在样本中逐条列翻转明细。

## 4. 验收画面说明（冻结）

- 真机打开方式：`start_cpu_fast_glasses.bat` 启动后，眼镜页 URL 加 `?rezoom=1`
  （`MAHJONG_CENTRAL_REZOOM=1` 环境变量同效）；HUD 对中央河牌行叠加 `牌名(二次)` 徽标
  ——来源 `rezoom_vote_v1` 且 changed=True 的行显示 `⇄新名`，投票不足显示 `?待票`。
- 离线验收画面：`outputs/handoff_1400/DS/r15_rezoom_preview.py --video data/uploads/麻将素材1.mp4
  --t 76.0` 出单帧三联图（原框裁剪 / 放大裁剪 / 投票结果叠加），产物
  `r15_rezoom_preview_*.jpg`。

## 5. 边界与纪律

- 独占面：`mahjong/rezoom_vote.py`（新）、`tests/test_rezoom_vote.py`（新）、flags.py 追加两行、
  `outputs/handoff_1400/DS/r15_*`（全部新件）。**不碰** vision_analyze/vision_auto/live_server 现有行
  （消费侧挂点接线在默认关字节等价验证通过后，由下轮或本轮追加最小 if 门控，每改一行验证一轮）。
- 留出段 280-320 封存：缓存构建/量化脚本 assert 拒绝跨段。
- 模型：复用 `models/mahjong-detect-ed-s-640.onnx` + `mahjong-cls-ed-s-224.onnx`（已 gitignore），
  不新增模型文件。
