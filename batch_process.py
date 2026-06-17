"""
Temu Anti-Price-Compare — 主控脚本
====================================
完整的 V1.0 + V2.0 防比价图片处理流水线。

流水线：
  输入图片 → V1.0 九宫格切割 → V2.0 超分重建 → 重组输出

使用方式：
  # V1.0 模式 (仅切割，无需 GPU)
  python batch_process.py -i ./input_images -o ./output_images

  # V2.0 模式 (切割 + 超分，需 GPU)
  python batch_process.py -i ./input_images -o ./output_images --super-res
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

from split_images import (
    batch_process as v1_batch,
    split_nine_grid,
    reassemble_nine_grid,
    GRID_ROWS,
    GRID_COLS,
)
from super_resolution import (
    batch_super_resolve,
    _init_model,
)
from PIL import Image


def run_pipeline(input_dir: Path, output_dir: Path, use_super_res: bool = False, model_path: str = "models/RealESRGAN_x4plus.pth") -> None:
    """执行完整的防比价图片处理流水线"""

    print("=" * 60)
    print("  Temu 九宫格防比价 — 全流程处理引擎")
    print("=" * 60)
    print(f"  输入目录:     {input_dir}")
    print(f"  输出目录:     {output_dir}")
    print(f"  模式:         {'V2.0 (切割 + 超分)' if use_super_res else 'V1.0 (仅切割)'}")
    print(f"  切割策略:     {GRID_ROWS}×{GRID_COLS} 网格")
    print("-" * 60)

    t0 = time.perf_counter()

    # ────────────────────────────────────────
    # V1.0: 九宫格切割 + 直接重组
    # ────────────────────────────────────────
    print("\n[阶段 1/2] V1.0 九宫格切割...")
    v1_result = v1_batch(input_dir, output_dir / "v1_output") if not use_super_res else None

    if not use_super_res:
        elapsed = time.perf_counter() - t0
        print(f"\n  ✅ V1.0 完成: {v1_result['total']} 张 | {v1_result['rate']} 张/分钟 | {v1_result['time']} 秒" if v1_result else "")
        print("=" * 60)
        return

    # ────────────────────────────────────────
    # V2.0: 切割 → 超分 → 重组
    # ────────────────────────────────────────
    extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    images = [p for p in input_dir.rglob("*") if p.suffix.lower() in extensions]

    if not images:
        print("  未找到图片文件")
        return

    blocks_dir = output_dir / "blocks"
    enhanced_dir = output_dir / "blocks_enhanced"
    final_dir = output_dir / "v2_output"

    # Step 1: 对所有图片执行九宫格切割
    all_blocks: dict[str, list[Path]] = {}
    for img_path in images:
        rel_name = str(img_path.relative_to(input_dir))
        blocks = split_nine_grid(img_path, blocks_dir / img_path.stem)
        all_blocks[rel_name] = blocks
    print(f"  切割完成: {len(images)} 张原图 → {sum(len(b) for b in all_blocks.values())} 个分块")

    # Step 2: AI 超分辨率重建 (V2.0 核心)
    print(f"\n[阶段 2/2] V2.0 AI 超分辨率重建...")
    print(f"  加载模型: Real-ESRGAN x4plus (RRDBNet)")
    _init_model(model_path)  # 预热模型

    sr_result = batch_super_resolve(blocks_dir, enhanced_dir, model_path)
    print(f"  超分完成: {sr_result['total']} 个分块 | {sr_result['time']} 秒")

    # Step 3: 用增强后的分块重新组装
    for img_path in images:
        img_stem = img_path.stem
        # 获取对应的增强分块
        enhanced_blocks = sorted(
            enhanced_dir.glob(f"{img_stem}/**/*.png"),
            key=lambda p: p.name
        )
        if not enhanced_blocks:
            # 回退到原始分块
            enhanced_blocks = sorted(
                blocks_dir.glob(f"{img_stem}/**/*.png"),
                key=lambda p: p.name
            )

        if len(enhanced_blocks) != GRID_ROWS * GRID_COLS:
            print(f"  [警告] {img_path.name}: 分块数异常 ({len(enhanced_blocks)})，跳过重组")
            continue

        with Image.open(img_path) as im:
            original_size = im.size

        out_path = final_dir / img_path.relative_to(input_dir).with_suffix(".png")
        reassemble_nine_grid(enhanced_blocks, out_path, original_size)

    elapsed = time.perf_counter() - t0
    print(f"\n  ✅ V2.0 全流程完成: {len(images)} 张 | {elapsed:.1f} 秒")
    print(f"  输出目录: {final_dir}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Temu 九宫格防比价 — 全流程主控引擎"
    )
    parser.add_argument(
        "--input", "-i", type=str, default="./input_images",
        help="输入图片目录 (默认: ./input_images)"
    )
    parser.add_argument(
        "--output", "-o", type=str, default="./output_images",
        help="输出图片目录 (默认: ./output_images)"
    )
    parser.add_argument(
        "--super-res", "-s", action="store_true",
        help="启用 V2.0 AI 超分辨率模式 (需 GPU + PyTorch)"
    )
    parser.add_argument(
        "--model", "-m", type=str, default="models/RealESRGAN_x4plus.pth",
        help="Real-ESRGAN 模型权重路径"
    )
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)

    if not input_dir.exists():
        print(f"\n[错误] 输入目录不存在: {input_dir}")
        print("  请将待处理图片放入 input_images/ 目录后重试。\n")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        run_pipeline(input_dir, output_dir, args.super_res, args.model)
    except KeyboardInterrupt:
        print("\n\n  用户中断处理。")
    except Exception as e:
        print(f"\n[致命错误] {e}")
        raise


if __name__ == "__main__":
    main()
