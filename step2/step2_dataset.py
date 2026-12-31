import argparse
import json
import os

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoProcessor

# ================= 配置区 =================
MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
TRAIN_JSONL = os.path.join("data", "cleaned", "train_windows.jsonl")
VAL_JSONL = os.path.join("data", "cleaned", "val_windows.jsonl")

# 锁死 560x420 (= 235200 像素)，阻止 Qwen2-VL 动态分辨率二次缩放
FIXED_PIXELS = 560 * 420

SYSTEM_PROMPT = (
    "你是一个魔兽争霸3(Warcraft III)操作智能体，"
    "根据连续4帧游戏画面与历史操作，输出下一200ms的键鼠动作。"
)
# ==========================================


class War3WindowDataset(Dataset):
    def __init__(self, jsonl_path: str):
        self.samples = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))
        if not self.samples:
            raise ValueError(f"数据集为空: {jsonl_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def find_last_subsequence(seq: list[int], pattern: list[int]) -> int:
    plen = len(pattern)
    for i in range(len(seq) - plen, -1, -1):
        if seq[i : i + plen] == pattern:
            return i
    return -1


class War3DataCollator:
    def __init__(self, processor):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        # Qwen2-VL ChatML 模板的助手回复前缀与结束符
        self.assistant_header_ids = self.tokenizer.encode(
            "<|im_start|>assistant\n", add_special_tokens=False
        )
        self.im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.image_pad_id = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")

    def _build_messages(self, actions: list[str]):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for act in actions:
            messages.append({"role": "user", "content": [{"type": "image"}]})
            messages.append({"role": "assistant", "content": act})
        return messages

    def __call__(self, batch_samples: list[dict]):
        texts = []
        flat_images = []

        for sample in batch_samples:
            messages = self._build_messages(sample["actions"])
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            texts.append(text)
            for img_path in sample["images"]:
                with Image.open(img_path) as im:
                    flat_images.append(im.convert("RGB"))

        batch = self.processor(
            text=texts,
            images=flat_images,
            padding=True,
            return_tensors="pt",
        )

        # 默认全部设为 -100（忽略梯度），仅解锁最后一个 Assistant 轮次 + <|im_end|>
        input_ids = batch["input_ids"]
        labels = torch.full_like(input_ids, -100)

        for i in range(input_ids.size(0)):
            ids = input_ids[i].tolist()
            header_pos = find_last_subsequence(ids, self.assistant_header_ids)
            if header_pos == -1:
                raise RuntimeError("未在输入序列中找到最后一轮 <|im_start|>assistant\\n 边界！")

            start = header_pos + len(self.assistant_header_ids)
            try:
                im_end_pos = ids.index(self.im_end_id, start)
            except ValueError as e:
                raise RuntimeError("未在最后一轮助手回复后找到 <|im_end|> 结束符！") from e

            # 闭区间包含 <|im_end|>，教模型输出完动作后立刻停止生成
            end = im_end_pos + 1
            labels[i, start:end] = input_ids[i, start:end]

        batch["labels"] = labels
        return batch


def load_processor(model_id: str = MODEL_ID):
    return AutoProcessor.from_pretrained(
        model_id,
        min_pixels=FIXED_PIXELS,
        max_pixels=FIXED_PIXELS,
    )


def verify_loss_mask(batch, collator: War3DataCollator, expected_target: str):
    input_ids = batch["input_ids"][0]
    labels = batch["labels"][0]
    tok = collator.tokenizer

    total_tokens = input_ids.numel()
    img_pad_mask = input_ids == collator.image_pad_id
    img_pad_cnt = int(img_pad_mask.sum().item())
    img_pad_unmasked = int((labels[img_pad_mask] != -100).sum().item())

    active_mask = labels != -100
    active_ids = input_ids[active_mask].tolist()
    decoded_active = tok.decode(active_ids, skip_special_tokens=False)

    print("=" * 64)
    print("【Step 2 Loss Mask 肉眼验收报告】")
    print(f"  input_ids 形状     : {tuple(batch['input_ids'].shape)}")
    print(f"  pixel_values 形状  : {tuple(batch['pixel_values'].shape)}")
    print(f"  image_grid_thw     : {batch['image_grid_thw'].tolist()}")
    print(f"  总 Token 数        : {total_tokens}")
    print(f"  <|image_pad|> 总数 : {img_pad_cnt} (预期 4帧×300 = 1200) | 泄露未Mask数: {img_pad_unmasked}")
    print(f"  参与算 Loss Token数: {len(active_ids)}")
    print(f"  原始目标动作       : {expected_target}")
    print(f"  实际算 Loss 解码   : {decoded_active}")
    print("=" * 64)

    assert img_pad_cnt == 1200, f"视觉 Token 数异常: {img_pad_cnt} != 1200"
    assert img_pad_unmasked == 0, "致命错误：存在未 Mask 的 <|image_pad|>！"
    assert decoded_active == f"{expected_target}<|im_end|>", (
        f"Loss Mask 对齐错位！实际={decoded_active!r} vs 预期={expected_target + '<|im_end|>'!r}"
    )
    print("✅ 验收通过：100% 视觉占位符/提示词/历史轮次已屏蔽，监督区严丝合缝！")


def smoke_test_forward_backward(batch, model_id: str):
    from transformers import Qwen2VLForConditionalGeneration

    print("\n正在加载 Qwen2-VL-2B (BF16) 执行单步 Forward + Backward 冒烟测试...")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        use_kernels=False,
    )
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()

    batch_gpu = {k: v.to("cuda") for k, v in batch.items()}
    torch.cuda.reset_peak_memory_stats()

    out = model(**batch_gpu)
    loss = out.loss
    loss.backward()

    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    loss_val = loss.item()
    print(f"  初始 Loss      : {loss_val:.4f} (正常范围通常在 2.0 ~ 6.0)")
    print(f"  单卡峰值显存   : {peak_gb:.2f} GB")
    assert torch.isfinite(loss), "Loss 出现 NaN 或 Inf！"
    print("✅ 前向/反向冒烟通过：无 OOM、无 NaN，RTX 5080 可直接开训 Step 3！")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--jsonl", default=TRAIN_JSONL)
    parser.add_argument(
        "--check-forward",
        action="store_true",
        help="顺带加载模型在 GPU 上跑 1 次 forward + backward 测显存与初始 Loss",
    )
    args = parser.parse_args()

    print(f"加载 Processor: {args.model_id}")
    processor = load_processor(args.model_id)
    dataset = War3WindowDataset(args.jsonl)
    collator = War3DataCollator(processor)

    # 找第一条非 idle 样本做验收打印，看得更直观
    sample_idx = next(
        (i for i, s in enumerate(dataset.samples) if s["target_action"] != "<|act|>idle<|/act|>"),
        0,
    )
    sample = dataset[sample_idx]
    batch = collator([sample])

    verify_loss_mask(batch, collator, expected_target=sample["target_action"])

    if args.check_forward:
        smoke_test_forward_backward(batch, args.model_id)


if __name__ == "__main__":
    main()