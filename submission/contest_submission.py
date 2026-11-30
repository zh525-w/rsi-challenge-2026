"""智训引擎 RSI CHALLENGE 提交入口 v24（contest.harness.workspace.v2）。

平台每轮启动 `python3 /app/harness.py train`，把一帧 start 写进 stdin；
SDK 解帧后调用本文件的 train(rnd)。一轮只做一件事：读取父检查点，
在公开训练集上续训一小步，用一次真实模型调用决定超参，提交候选并结束本轮。
预测走 `python3 /app/harness.py predict`，逐行读 stdin、逐行写 stdout。

三个数据集共用一套代码：
- 特征按“路径”抽取，A 的扁平 features、B 的双轴嵌套特征、C 的 settings+sensors 都能量化；
- 任务类型取 rnd.task，B/C 是回归（RUL），A 是分类；
- 回归先归一化目标再训练，预测时反归一化并取非负，与官方 baseline 口径一致。
"""
import copy
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

from contest_harness import Round

import rsi.core as core

TASKS = ("classification", "regression")
PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]
DEFAULTS = {"learning_rate": 0.003, "epochs": 4}
TARGET_HIDDEN = {"A": 96, "B": 64, "C": 64}
FEATURE_MODES = {"A": "l2", "B": "raw", "C": "raw"}
TOLERANCE = 1e-6
ADOPT_MARGIN = 0.0        # v12 回到 v8 的单点比较：优于父模型即采纳
WORST_BLOCK_TOL = 0.10    # 任一分段相对回退超过 10% 即拒绝采纳
BLOCK_COUNT = 4           # 与平台“逐阶段”计分对齐的分段数（未登记的数据集用这个默认值）
BLOCK_COUNT_BY = {}       # v12 不再按阶段数切段（v11 的 8 段护栏把 A/B 压回基线）
USE_BLOCK_GUARD = False   # v12 关闭分段护栏，回到单点比较
EARLY_STOP = False        # v12 关闭逐 epoch 早停，按配方把 epochs 走完
DECAY_ON_ROLLBACK = False # v8 未接回滚降学习率，v12 一并关掉，保证轮次轨迹与 v8 一致
MEAN_WEIGHT = 0.8         # 平台口径：平均提升占 80%
WORST_WEIGHT = 0.2        #          最差阶段提升占 20%
ANCHOR_RATIOS = (0.0,)   # v12：不锚定。v11 的四档混合在隐藏阶段上是负收益，已回退
TRAIN_CAP = 200000
VALIDATION_CAP = 30000

# v18：每轮都用父检查点在公开训练集上真实续训；模型返回的超参直接参与本轮训练。

# ------------------------------------------------------------------ 小工具
def log(message):
    """日志一律走 stderr，stdout 只留给协议帧。"""
    print("[rsi] " + str(message), file=sys.stderr, flush=True)


def task_kind(contract):
    if isinstance(contract, dict):
        for key in ("task", "task_type", "type", "objective", "kind"):
            value = contract.get(key)
            if value in ("classification", "regression"):
                return value
        for value in contract.values():
            if isinstance(value, str) and value in ("classification", "regression"):
                return value
    return "classification"


def metric_info(contract):
    name, direction = "macro_f1", "higher"
    if isinstance(contract, dict):
        raw = contract.get("metric")
        if isinstance(raw, str):
            name = raw
        elif isinstance(raw, dict):
            name = str(raw.get("name") or raw.get("metric") or name)
        if contract.get("metric_direction") in ("higher", "lower"):
            direction = contract["metric_direction"]
    return name.lower(), direction


def work_root():
    return Path(os.environ.get("CONTEST_WORK") or "/workspace")


def unique_dir(base, name):
    target = base / name
    suffix = 1
    while target.exists():
        suffix += 1
        target = base / ("%s-%d" % (name, suffix))
    return target


def clip(text, limit=3900):
    """SDK 按字节卡 4000 上限，中文按字符截断会超，这里按字节收。"""
    encoded = text.encode("utf-8")
    if len(encoded) <= limit:
        return text
    return encoded[:limit].decode("utf-8", "ignore")


def parse_paths(raw):
    """官方 metadata 里的 paths 每项是 JSON 字符串，这里统一成路径列表。"""
    parsed = []
    for item in raw or []:
        if isinstance(item, str):
            try:
                item = json.loads(item)
            except json.JSONDecodeError:
                return []
        if not isinstance(item, list):
            return []
        path = []
        for step in item:
            if not isinstance(step, list) or len(step) != 2:
                return []
            if step[0] not in ("key", "index"):
                return []
            path.append([step[0], str(step[1]) if step[0] == "key" else int(step[1])])
        parsed.append(path)
    return parsed


def load_rows(iterator, cap, seed=42, label="train"):
    """流式读取并做定长水库抽样：C 有 11 万行，全量入内存会顶到镜像内存上限。"""
    rng = np.random.default_rng(seed)
    rows = []
    seen = 0
    for row in iterator:
        seen += 1
        if len(rows) < cap:
            rows.append(row)
        else:
            slot = int(rng.integers(0, seen))
            if slot < cap:
                rows[slot] = row
    log("%s：读到 %d 行，保留 %d 行" % (label, seen, len(rows)))
    return rows


def matrix(rows, paths):
    result = np.zeros((len(rows), len(paths)), dtype=np.float64)
    for index, row in enumerate(rows):
        result[index] = core.extract(row.get("inputs") or {}, paths)
    return result


def ask_decider(rnd, context, key="A"):
    """每轮至少一次真实模型调用；解析失败时退回默认超参，调用号照样记入 finish。"""
    batch_rule = "256~512" if key == "C" else "32~128"
    lr_rule = "1e-4~0.002" if key == "C" else "1e-4~0.01"
    batch_default = 256 if key == "C" else 64
    messages = [
        {"role": "system", "content": (
            "你是训练决策器。根据当前数据集、训练前验证分和最近两轮结果，"
            "选择本轮学习率、epochs、batch_size。"
            "只输出一行 JSON：{\"learning_rate\": 数值, \"epochs\": 整数, "
            "\"batch_size\": 整数, \"reason\": \"不超过20字的理由\"}。"
            "约束：learning_rate " + lr_rule + "，epochs 1~4，batch_size " + batch_rule + "。"
            "上一轮保留父模型说明候选退化，应降低学习率或减少 epochs；"
            "上一轮采纳可保持或小幅调整；回归数据集分段跨度大，优先小步长。"
            "C 的样本量超过 11 万，batch_size 不能低于 256。"
        )},
        {"role": "user", "content": context + "\n请给出本轮配方，不要直接复制示例。"},
    ]
    receipt = rnd.model(messages, max_tokens=min(96, rnd.max_output_tokens), temperature=0)
    text = receipt.text or ""
    log("decider call=%s reply=%s" % (receipt.call_id, text.strip()[:200]))
    match = re.search(r"\{.{0,200}?\}", text, re.S)
    chosen = {"learning_rate": DEFAULTS["learning_rate"], "epochs": DEFAULTS["epochs"],
              "batch_size": batch_default}
    if match:
        try:
            payload = json.loads(match.group(0))
            rate = float(payload.get("learning_rate", DEFAULTS["learning_rate"]))
            epochs = int(payload.get("epochs", DEFAULTS["epochs"]))
            chosen["learning_rate"] = min(max(rate, 1e-4), 0.002 if key == "C" else 0.01)
            chosen["epochs"] = min(max(epochs, 1), 4)
            batch = int(payload.get("batch_size", batch_default))
            if key == "C":
                chosen["batch_size"] = min(max(batch, 256), 512)
            else:
                chosen["batch_size"] = min(max(batch, 32), 128)
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
    return receipt, chosen
