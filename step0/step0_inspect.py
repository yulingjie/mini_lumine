"""Step 0: Load and inspect Qwen/Qwen2-VL-2B-Instruct."""

import time
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"


def format_params(num: int) -> str:
    if num >= 1e9:
        return f"{num / 1e9:.2f}B"
    if num >= 1e6:
        return f"{num / 1e6:.2f}M"
    return str(num)

def print_merger(module, inp, out):
    print("进入 :", inp[0].shape)
    print("走出 :", out.shape)

def make_hook(name):
    def hook(module, inp, out):
        # 有些层的输入/输出是 tuple，这里统一安全地取出第一个张量
        in_t = inp[0] if isinstance(inp, tuple) and len(inp) > 0 else inp
        out_t = out[0] if isinstance(out, tuple) else out

        in_shape = tuple(in_t.shape) if hasattr(in_t, "shape") else "N/A"
        out_shape = tuple(out_t.shape) if hasattr(out_t, "shape") else "N/A"
        print(f"{name:20s} | in: {str(in_shape):18s} -> out: {out_shape}")
    return hook

def main() -> None:
    print(f"Loading {MODEL_ID} ...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="auto",
        use_kernels=False,
    )
    model.eval()

    # 1. Basic model & VRAM info
    total_params = sum(p.numel() for p in model.parameters())
    visual_params = sum(p.numel() for p in model.model.visual.parameters()) if hasattr(model, "model") and hasattr(model.model, "visual") else sum(p.numel() for p in model.visual.parameters())
    lm_params = total_params - visual_params
    vram_gb = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0

    print("\n=== Model Summary ===")
    print(f"Class         : {type(model).__name__}")
    print(f"Dtype / Device: {model.dtype} / {model.device}")
    print(f"Total Params  : {format_params(total_params)} ({total_params:,})")
    print(f"  Vision      : {format_params(visual_params)} ({visual_params:,})")
    print(f"  LM + Head   : {format_params(lm_params)} ({lm_params:,})")
    print(f"VRAM Allocated: {vram_gb:.2f} GB")
    print(model.model.visual.merger)
    print("Merger params:", sum(p.numel() for p in model.model.visual.merger.parameters()))

    img = Image.new("RGB", (448,252), color= (128,128,128))

    messages = [ 
        {
            "role": "user",
            "content": [
                {"type":"image"},
                {"type": "text", "text": "描述这张图"},
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    print(text)

    inputs = processor(text=[text], images=[img], return_tensors="pt").to("cuda")

    print("image_grid_thw :", inputs["image_grid_thw"])
    print("pixel_values   :", inputs["pixel_values"].shape)
    print("input_ids      :", inputs["input_ids"].shape)
    print("151655 坑位个数:", (inputs["input_ids"] == 151655).sum().item())

    ids = inputs["input_ids"][0].tolist()
    non_img = [(i, tid, processor.tokenizer.decode([tid])) for i, tid in enumerate(ids) if tid != 151655]
    for idx, tid, tok in non_img:
        print(f"pos={idx:3d} | id={tid:6d} | {repr(tok)}")

    print("visual.blocks[-1] :", model.model.visual.blocks[-1])

    with torch.no_grad():
        for _ in range(2):
            _ = model.model(**inputs)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        for _ in range(10):
            _ = model.model(**inputs)

        torch.cuda.synchronize()

        avg_ms = (time.perf_counter() - t0) / 10 * 1000
        peak_gb = torch.cuda.max_memory_allocated()/ ( 1024 **3)

    print(f"5080 BF16 单帧前向平均耗时: {avg_ms:.2f} ms | 峰值显存: {peak_gb:.2f} GB")


    with torch.no_grad():
        # Warmup
        _ = model.generate(**inputs, max_new_tokens=16, do_sample=False)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        out_ids = model.generate(**inputs, max_new_tokens=16, do_sample=False)
        torch.cuda.synchronize()
        gen_ms = (time.perf_counter() - t0) * 1000

    print(f"生成 16 个 Token 总耗时 (Prefill + 15步 Decode): {gen_ms:.2f} ms")
    print(f"推算平均每步 Decode 耗时: {(gen_ms - avg_ms) / 15:.2f} ms/token")

if __name__ == "__main__":
    main()
