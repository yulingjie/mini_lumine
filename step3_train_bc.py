import argparse
import json
import os
import re
import time

from PIL import Image
from peft import LoraConfig, get_peft_model
import torch
from torch.utils.data import DataLoader
from transformers import (
    Qwen2VLForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)

from step2.step2_dataset import (
    MODEL_ID,
    SYSTEM_PROMPT,
    TRAIN_JSONL,
    VAL_JSONL,
    War3DataCollator,
    War3WindowDataset,
    load_processor,
)

# ================= 动作解析工具（用于验证集生成验收） =================
ACT_WRAP_RE = re.compile(r"^<\|act\|>(.+?)<\|/act\|>$")
CLICK_RE = re.compile(r"([RL])\((\d+),(\d+)\)")


def extract_primary_type(action_str: str) -> str:
    m = ACT_WRAP_RE.match(action_str.strip())
    if not m:
        return "INVALID"
    body = m.group(1).strip()
    if body == "idle":
        return "idle"
    first = body.split(";")[0].strip()
    for prefix in ("R(", "L(", "D(", "K("):
        if first.startswith(prefix):
            return prefix[0]
    return "OTHER"


def extract_first_click(action_str: str):
    m = CLICK_RE.search(action_str)
    if not m:
        return None
    return m.group(1), int(m.group(2)), int(m.group(3))


def build_eval_messages(actions: list[str]):
    """前 3 帧给图+历史动作，第 4 帧只给图，考模型预测当前动作"""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for act in actions[:-1]:
        messages.append({"role": "user", "content": [{"type": "image"}]})
        messages.append({"role": "assistant", "content": act})
    messages.append({"role": "user", "content": [{"type": "image"}]})
    return messages


def enable_ckpt(model):
    if hasattr(model, "activation_checkpointing_enable"):
        try:
            model.activation_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            return
        except TypeError:
            pass
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )


@torch.inference_mode()
def evaluate_loss(model, val_loader, device):
    model.eval()
    total_loss = 0.0
    total_steps = 0
    for batch in val_loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**batch)
        total_loss += out.loss.item()
        total_steps += 1
    model.train()
    return total_loss / max(1, total_steps)


@torch.inference_mode()
def evaluate_generation(model, processor, val_dataset, device, max_samples=60):
    model.eval()
    prev_use_cache = model.config.use_cache
    model.config.use_cache = True

    tok = processor.tokenizer
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")

    n = min(max_samples, len(val_dataset))
    valid_syntax = 0
    type_match = 0
    exact_match = 0
    click_errors = []
    preview_rows = []

    t0 = time.time()
    for idx in range(n):
        sample = val_dataset[idx]
        gt = sample["target_action"].strip()

        messages = build_eval_messages(sample["actions"])
        prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        imgs = []
        for p in sample["images"]:
            with Image.open(p) as im:
                imgs.append(im.convert("RGB"))

        inputs = processor(text=[prompt], images=imgs, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=48,
                do_sample=False,
                eos_token_id=im_end_id,
                pad_token_id=tok.pad_token_id,
            )

        new_ids = gen_ids[0, inputs["input_ids"].shape[1] :]
        pred = tok.decode(new_ids, skip_special_tokens=True).strip()

        gt_type = extract_primary_type(gt)
        pred_type = extract_primary_type(pred)

        if pred_type != "INVALID":
            valid_syntax += 1
        if pred_type == gt_type:
            type_match += 1
        if pred == gt:
            exact_match += 1

        gt_click = extract_first_click(gt)
        pred_click = extract_first_click(pred)
        if gt_click and pred_click and gt_click[0] == pred_click[0]:
            dx = abs(gt_click[1] - pred_click[1])
            dy = abs(gt_click[2] - pred_click[2])
            click_errors.append((dx + dy) / 2.0)

        if len(preview_rows) < 8:
            preview_rows.append((sample["target_frame_id"], gt, pred))

    elapsed = time.time() - t0
    model.config.use_cache = prev_use_cache
    model.train()

    avg_mae = sum(click_errors) / len(click_errors) if click_errors else float("nan")
    print("\n" + "=" * 68)
    print(f"【验证集自回归生成验收】(抽测 {n} 条 | 平均单步耗时 {elapsed / n * 1000:.1f} ms)")
    print(f"  正则语法合法率 : {valid_syntax}/{n} ({valid_syntax / n * 100:.1f}%)")
    print(f"  主动作类别一致 : {type_match}/{n} ({type_match / n * 100:.1f}%)")
    print(f"  完全逐字匹配率 : {exact_match}/{n} ({exact_match / n * 100:.1f}%)")
    if click_errors:
        print(f"  点击坐标 MAE   : {avg_mae:.1f} / 1000 (统计 {len(click_errors)} 次同类点击)")
    print("-" * 68)
    print("  前 8 条肉眼抽查 (真实 vs 预测):")
    for fid, gt, pred in preview_rows:
        mark = "✓" if extract_primary_type(gt) == extract_primary_type(pred) else "·"
        print(f"   [{mark}] 帧 {fid:05d} | 真实: {gt:32s} | 预测: {pred}")
    print("=" * 68)

    return {
        "n": n,
        "syntax_valid_rate": valid_syntax / n,
        "type_match_rate": type_match / n,
        "exact_match_rate": exact_match / n,
        "click_mae": None if not click_errors else avg_mae,
        "avg_gen_ms": elapsed / n * 1000,
    }


def main():
    parser = argparse.ArgumentParser(description="Step 3: War3 Stage 1 Behavior Cloning")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--train-jsonl", default=TRAIN_JSONL)
    parser.add_argument("--val-jsonl", default=VAL_JSONL)
    parser.add_argument("--out-dir", default=os.path.join("outputs", "stage1_bc"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4, help="LLM LoRA 学习率")
    parser.add_argument("--merger-lr", type=float, default=5e-5, help="跨模态 Merger 学习率")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--freeze-merger", action="store_true", help="消融实验 A：冻结 Merger 只训 LLM LoRA")
    parser.add_argument("--eval-samples", type=int, default=60, help="训练结束后自回归抽测样本数")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")

    os.makedirs(args.out_dir, exist_ok=True)
    best_dir = os.path.join(args.out_dir, "best")

    print(f"加载 Processor 与数据集: {args.model_id}")
    processor = load_processor(args.model_id)
    train_ds = War3WindowDataset(args.train_jsonl)
    val_ds = War3WindowDataset(args.val_jsonl)
    collator = War3DataCollator(processor)

    # Windows 下 num_workers=0 最稳定，避免进程 spawn 序列化开销
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=0,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
        pin_memory=True,
    )

    print("加载 Qwen2-VL-2B-Instruct (BF16)...")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        use_kernels=False,
    )
    model.config.use_cache = False
    enable_ckpt(model)
    model.enable_input_require_grads()

    # 配置 LoRA（仅挂载 LLM 7 个线性层）+ 选择性全参解冻跨模态 visual.merger
    modules_to_save = None if args.freeze_merger else ["merger"]
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        modules_to_save=modules_to_save,
    )
    model = get_peft_model(model, lora_cfg)

    # 拆分参数组：LoRA 与 Merger 使用差分学习率
    lora_params, merger_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "merger" in name:
            merger_params.append(p)
        else:
            lora_params.append(p)

    total_p = sum(p.numel() for p in model.parameters())
    lora_p = sum(p.numel() for p in lora_params)
    merger_p = sum(p.numel() for p in merger_params)
    print("=" * 68)
    print(f"参数统计 | 总参数: {total_p / 1e6:.1f} M")
    print(f"  可训练 LoRA   : {lora_p / 1e6:.2f} M (lr={args.lr})")
    print(f"  可训练 Merger : {merger_p / 1e6:.2f} M (lr={args.merger_lr if not args.freeze_merger else 'FROZEN'})")
    print(f"  训练样本: {len(train_ds)} | 验证样本: {len(val_ds)} | 等效 Batch: {args.batch_size * args.grad_accum}")
    print("=" * 68)
    if not args.freeze_merger and merger_p == 0:
        raise RuntimeError("未匹配到 visual.merger 参数！请检查模型模块命名。")

    param_groups = [{"params": lora_params, "lr": args.lr, "weight_decay": 0.01}]
    if merger_params:
        param_groups.append({"params": merger_params, "lr": args.merger_lr, "weight_decay": 0.01})

    try:
        optimizer = torch.optim.AdamW(param_groups, fused=True)
    except TypeError:
        optimizer = torch.optim.AdamW(param_groups)

    steps_per_epoch = (len(train_loader) + args.grad_accum - 1) // args.grad_accum
    total_opt_steps = steps_per_epoch * args.epochs
    warmup_steps = max(5, int(total_opt_steps * 0.08))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps
    )

    init_val = evaluate_loss(model, val_loader, device)
    print(f"[Epoch 0 | 微调前基线] Val Loss = {init_val:.4f}")

    best_val = init_val
    history = [{"epoch": 0, "val_loss": init_val}]
    trainable_all = lora_params + merger_params

    global_step = 0
    torch.cuda.reset_peak_memory_stats()
    train_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        log_loss = 0.0
        log_cnt = 0
        ep_start = time.time()

        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**batch)
                loss = out.loss / args.grad_accum

            loss.backward()
            raw_loss = out.loss.item()
            running_loss += raw_loss
            log_loss += raw_loss
            log_cnt += 1

            is_update = (step % args.grad_accum == 0) or (step == len(train_loader))
            if is_update:
                torch.nn.utils.clip_grad_norm_(trainable_all, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 15 == 0 or step == len(train_loader):
                    cur_lr = scheduler.get_last_lr()[0]
                    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                    print(
                        f"  Epoch {epoch}/{args.epochs} | Step {global_step:3d}/{total_opt_steps} "
                        f"| Train Loss: {log_loss / log_cnt:.4f} | LR: {cur_lr:.2e} | Peak VRAM: {peak_gb:.2f} GB"
                    )
                    log_loss, log_cnt = 0.0, 0

        avg_train = running_loss / len(train_loader)
        val_loss = evaluate_loss(model, val_loader, device)
        ep_sec = time.time() - ep_start
        print(
            f"[Epoch {epoch}/{args.epochs} 完成 | {ep_sec:.1f}s] "
            f"Train Loss = {avg_train:.4f} | Val Loss = {val_loss:.4f}"
        )

        history.append(
            {"epoch": epoch, "train_loss": avg_train, "val_loss": val_loss, "sec": ep_sec}
        )

        if val_loss < best_val:
            best_val = val_loss
            model.save_pretrained(best_dir)
            processor.save_pretrained(best_dir)
            print(f"  ★ 新最优验证 Loss ({best_val:.4f})，已保存至: {best_dir}")

    total_min = (time.time() - train_start) / 60.0
    print(f"\n训练全部完成！总耗时 {total_min:.1f} 分钟 | 历史最优 Val Loss = {best_val:.4f}")

    # 用最终/最优权重跑一次真实自回归生成抽测
    gen_metrics = evaluate_generation(
        model, processor, val_ds, device, max_samples=args.eval_samples
    )

    with open(os.path.join(args.out_dir, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "history": history, "gen_metrics": gen_metrics}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()