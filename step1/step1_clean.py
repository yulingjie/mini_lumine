import glob
import json
import os
import random
from collections import Counter

from PIL import Image

# ================= 配置区 =================
RAW_ROOT = os.path.join("data", "raw")
OUT_DIR = os.path.join("data", "cleaned")

FPS = 5
WINDOW_SIZE = 4         # 每条样本看连续 4 帧 (t-3, t-2, t-1, t)
TRIM_HEAD = 10          # 裁掉开头 2 秒 (10 帧)
TRIM_TAIL = 10          # 裁掉结尾 2 秒 (10 帧)
IDLE_KEEP_RATIO = 0.05  # 丢弃 95% 发呆帧，保留 5%
VAL_RATIO = 0.10        # 最后 10% 时段作为独立验证集
SPLIT_GAP = 10          # 训练集与验证集之间留 2 秒隔离带，防画面泄漏
SEED = 42
# ==========================================

IDLE_ACT = "<|act|>idle<|/act|>"


def parse_action_types(action_str: str):
    body = action_str.replace("<|act|>", "").replace("<|/act|>", "").strip()
    if not body or body == "idle":
        return ["idle"]
    types = []
    for tok in body.split(";"):
        tok = tok.strip()
        if tok.startswith("R("):
            types.append("R(右键)")
        elif tok.startswith("L("):
            types.append("L(左键)")
        elif tok.startswith("D("):
            types.append("D(框选)")
        elif tok.startswith("K("):
            types.append("K(按键)")
        elif tok:
            types.append("Other")
    return types or ["idle"]


def load_episodes():
    ep_dirs = sorted(glob.glob(os.path.join(RAW_ROOT, "ep_*")))
    min_frames = TRIM_HEAD + TRIM_TAIL + WINDOW_SIZE + SPLIT_GAP + 5
    episodes = []
    for ep_dir in ep_dirs:
        log_path = os.path.join(ep_dir, "actions.jsonl")
        if not os.path.isfile(log_path):
            continue
        records = []
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rec["img_path"] = os.path.join(ep_dir, rec["image"]).replace("\\", "/")
                records.append(rec)
        if len(records) >= min_frames:
            episodes.append((os.path.basename(ep_dir), records))
        else:
            print(f"[跳过过短片段] {ep_dir} (仅 {len(records)} 帧，少于 {min_frames} 帧)")
    return episodes


def check_images(episodes, sample_n=20):
    all_imgs = [r["img_path"] for _, recs in episodes for r in recs]
    missing = sum(1 for p in all_imgs if not os.path.isfile(p))
    sample_paths = random.sample(all_imgs, min(sample_n, len(all_imgs)))
    sizes = set()
    black_cnt = 0
    for p in sample_paths:
        if not os.path.isfile(p):
            continue
        with Image.open(p) as im:
            sizes.add(im.size)
            extrema = im.getextrema()
            if isinstance(extrema[0], tuple):
                is_black = max(hi for _, hi in extrema) == 0
            else:
                is_black = extrema[1] == 0
            if is_black:
                black_cnt += 1
    return len(all_imgs), missing, sizes, black_cnt


def build_windows(records, start_idx, end_idx, ep_name):
    """在 [start_idx, end_idx) 范围内构造连续 WINDOW_SIZE 帧滑窗样本"""
    samples = []
    for t in range(max(start_idx, WINDOW_SIZE - 1), end_idx):
        win = records[t - WINDOW_SIZE + 1 : t + 1]
        samples.append({
            "episode": ep_name,
            "target_frame_id": win[-1]["frame_id"],
            "images": [w["img_path"] for w in win],
            "actions": [w["action"] for w in win],
            "target_action": win[-1]["action"],
        })
    return samples


def downsample_idle(samples, keep_ratio, rng):
    active = [s for s in samples if s["target_action"] != IDLE_ACT]
    idles = [s for s in samples if s["target_action"] == IDLE_ACT]
    keep_n = max(1, int(round(len(idles) * keep_ratio))) if idles else 0
    kept_idles = rng.sample(idles, keep_n) if keep_n > 0 else []
    merged = active + kept_idles
    merged.sort(key=lambda x: (x["episode"], x["target_frame_id"]))
    return merged, len(active), len(idles), len(kept_idles)


def print_dist(title, samples):
    total = len(samples)
    if total == 0:
        print(f"\n=== {title}: 0 样本 ===")
        return
    cat_counter = Counter()
    key_counter = Counter()
    idle_frames = 0
    for s in samples:
        act = s["target_action"]
        if act == IDLE_ACT:
            idle_frames += 1
        for c in parse_action_types(act):
            cat_counter[c] += 1
        body = act.replace("<|act|>", "").replace("<|/act|>", "")
        for tok in body.split(";"):
            if tok.startswith("K(") and tok.endswith(")"):
                key_counter[tok] += 1

    print(f"\n=== {title} (共 {total} 条样本 | idle占比: {idle_frames / total * 100:.1f}%) ===")
    total_events = sum(cat_counter.values())
    for k, v in cat_counter.most_common():
        bar = "█" * int(v / total_events * 30)
        print(f"  {k:8s}: {v:5d} ({v / total_events * 100:5.1f}%) {bar}")
    if key_counter:
        top_keys = ", ".join(f"{k}:{v}" for k, v in key_counter.most_common(10))
        print(f"  常用按键 Top10: {top_keys}")


def save_jsonl(path, items):
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main():
    rng = random.Random(SEED)
    episodes = load_episodes()
    if not episodes:
        raise SystemExit(f"未在 {RAW_ROOT} 下找到有效录屏数据！")

    total_imgs, missing, sizes, black_cnt = check_images(episodes)
    print("=" * 64)
    print(f"扫描到 {len(episodes)} 个片段 | 原始总帧数: {total_imgs} ({total_imgs / FPS / 60:.1f} 分钟)")
    print(f"图片体检: 缺失={missing} 张 | 抽检分辨率={sizes} | 黑屏={black_cnt} 张")
    print("=" * 64)

    raw_train_all, raw_val_all = [], []
    for ep_name, recs in episodes:
        valid_start = TRIM_HEAD
        valid_end = len(recs) - TRIM_TAIL
        valid_len = valid_end - valid_start

        # 按时间顺序切 90% 训练 / 2秒隔离带 / 10% 验证
        split_pt = valid_start + int(valid_len * (1.0 - VAL_RATIO))
        train_end = max(valid_start + WINDOW_SIZE, split_pt - SPLIT_GAP)
        val_start = min(valid_end, split_pt)

        raw_train_all.extend(build_windows(recs, valid_start, train_end, ep_name))
        raw_val_all.extend(build_windows(recs, val_start, valid_end, ep_name))

    print_dist("清洗前（全量有效时段）", raw_train_all + raw_val_all)

    clean_train, tr_act, tr_idle_orig, tr_idle_keep = downsample_idle(raw_train_all, IDLE_KEEP_RATIO, rng)
    clean_val, va_act, va_idle_orig, va_idle_keep = downsample_idle(raw_val_all, IDLE_KEEP_RATIO, rng)

    print_dist("清洗后 - 训练集 (Train)", clean_train)
    print_dist("清洗后 - 验证集 (Val)", clean_val)

    os.makedirs(OUT_DIR, exist_ok=True)
    train_path = os.path.join(OUT_DIR, "train_windows.jsonl")
    val_path = os.path.join(OUT_DIR, "val_windows.jsonl")
    save_jsonl(train_path, clean_train)
    save_jsonl(val_path, clean_val)

    print("\n" + "=" * 64)
    print("清洗完成！已写入:")
    print(f"  训练集: {train_path} ({len(clean_train)} 条 | 活跃={tr_act}, 保留idle={tr_idle_keep}/{tr_idle_orig})")
    print(f"  验证集: {val_path} ({len(clean_val)} 条 | 活跃={va_act}, 保留idle={va_idle_keep}/{va_idle_orig})")
    print("=" * 64)


if __name__ == "__main__":
    main()