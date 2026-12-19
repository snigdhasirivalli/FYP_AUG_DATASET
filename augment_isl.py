"""
ISL Video Augmentation Pipeline
Follows Video_Augmentation_Guide.pdf for Sign-Language Avatar Dataset (ISL).
Memory-efficient streaming implementation.
"""

import argparse
import concurrent.futures
import gc
import os
from pathlib import Path
import time

import cv2
import numpy as np


def generate_background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a synthetic background (solid, gradient, blurred texture, or subtle pattern)."""
    bg_type = rng.choice(["solid", "gradient", "texture", "roomshelf"])

    if bg_type == "solid":
        while True:
            color = rng.integers(25, 230, size=(1, 1, 3), dtype=np.uint8)
            # Avoid pure green-screen colors (G much higher than R and B)
            b, g, r = int(color[0, 0, 0]), int(color[0, 0, 1]), int(color[0, 0, 2])
            if not (g > r + 30 and g > b + 30):
                break
        return np.broadcast_to(color, (h, w, 3)).copy()

    if bg_type == "gradient":
        c1 = rng.integers(20, 220, size=3).astype(np.float32)
        c2 = rng.integers(20, 220, size=3).astype(np.float32)
        angle = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        proj = (xx / w - 0.5) * np.cos(angle) + (yy / h - 0.5) * np.sin(angle)
        t = np.clip(proj + 0.5, 0.0, 1.0)[..., None]
        bg = c1 * (1.0 - t) + c2 * t
        return np.clip(bg, 0, 255).astype(np.uint8)

    if bg_type == "texture":
        small_h, small_w = max(8, h // 32), max(8, w // 32)
        noise = rng.integers(20, 235, size=(small_h, small_w, 3), dtype=np.uint8)
        bg = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
        bg = cv2.GaussianBlur(bg, (31, 31), 0)
        return bg

    c1 = rng.integers(40, 200, size=3).astype(np.float32)
    c2 = np.clip(c1 + rng.integers(-40, 40, size=3), 20, 235).astype(np.float32)
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    bg = np.broadcast_to(c1 * (1 - t) + c2 * t, (h, w, 3)).copy().astype(np.uint8)
    for _ in range(int(rng.integers(2, 5))):
        x1 = int(rng.integers(0, w - 40))
        y1 = int(rng.integers(0, h - 40))
        x2 = int(min(w, x1 + rng.integers(40, w // 3)))
        y2 = int(min(h, y1 + rng.integers(40, h // 3)))
        col = tuple(int(c) for c in rng.integers(30, 220, size=3))
        cv2.rectangle(bg, (x1, y1), (x2, y2), col, -1)
    bg = cv2.GaussianBlur(bg, (25, 25), 0)
    return bg


def replace_green_screen_and_mask_logo(
    frame: np.ndarray,
    bg_f32: np.ndarray,
    morph_kernel: np.ndarray,
) -> np.ndarray:
    """Chroma-key out the green screen, suppress green spill, and mask top-right logo."""
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    green_mask = cv2.inRange(
        hsv, np.array([30, 50, 50], dtype=np.uint8), np.array([88, 255, 255], dtype=np.uint8)
    )

    # Mask top-right logo region (approx y < 135, x > 560 in 702x702)
    logo_y = int(round(h * (135.0 / 702.0)))
    logo_x = int(round(w * (560.0 / 702.0)))
    green_mask[0:logo_y, logo_x:w] = 255

    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, morph_kernel, iterations=1)
    green_mask = cv2.dilate(green_mask, morph_kernel, iterations=1)
    alpha_bg = cv2.GaussianBlur(green_mask.astype(np.float32) / 255.0, (5, 5), 0)[..., None]

    fg = frame.astype(np.float32)
    b, g, r = fg[:, :, 0], fg[:, :, 1], fg[:, :, 2]
    rb_avg = 0.5 * (r + b)
    spill = np.maximum(0.0, g - rb_avg)
    edge_weight = np.clip(alpha_bg[:, :, 0] * 1.5, 0.0, 1.0)
    fg[:, :, 1] = g - spill * 0.7 * edge_weight

    out = fg * (1.0 - alpha_bg) + bg_f32 * alpha_bg
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_photometric_and_geometric(
    frame: np.ndarray,
    M: np.ndarray,
    alpha_contrast: float,
    beta_bright: float,
    hue_shift: int,
    sat_scale: float,
    blur_ksize: int,
    noise_std: float,
    jpeg_quality: int,
    occlusion_rect: tuple[int, int, int, int, tuple[int, int, int]] | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply consistent per-clip geometric and photometric augmentations to a frame."""
    h, w = frame.shape[:2]

    out = cv2.warpAffine(
        frame, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )

    if hue_shift != 0 or abs(sat_scale - 1.0) > 1e-3:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.int16)
        hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift) % 180
        hsv[:, :, 1] = np.clip(hsv[:, :, 1].astype(np.float32) * sat_scale, 0, 255).astype(np.int16)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    if abs(alpha_contrast - 1.0) > 1e-3 or abs(beta_bright) > 1e-3:
        out = np.clip(out.astype(np.float32) * alpha_contrast + beta_bright, 0, 255).astype(np.uint8)

    if occlusion_rect is not None:
        ox1, oy1, ox2, oy2, ocol = occlusion_rect
        cv2.rectangle(out, (ox1, oy1), (ox2, oy2), ocol, -1)

    if blur_ksize > 0:
        out = cv2.GaussianBlur(out, (blur_ksize, blur_ksize), 0)

    if noise_std > 0:
        noise = rng.normal(0.0, noise_std, out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if jpeg_quality > 0:
        ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        if ok:
            out = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    return out


def compute_temporal_indices(
    total_frames: int,
    src_fps: float,
    target_fps: float,
    rng: np.random.Generator,
) -> list[int]:
    """Compute frame indices for 25fps resampling, speed (0.8x-1.2x), trim, and 5-10% dropout."""
    if total_frames <= 0:
        return []

    speed = float(rng.uniform(0.80, 1.20))
    duration = total_frames / max(src_fps, 1.0)
    out_count = max(8, int(round((duration / speed) * target_fps)))
    seq = np.linspace(0, total_frames - 1, out_count).round().astype(int).tolist()

    if len(seq) >= 16:
        max_trim = min(3, len(seq) // 10)
        trim_start = int(rng.integers(0, max_trim + 1))
        trim_end = int(rng.integers(0, max_trim + 1))
        seq = seq[trim_start:-trim_end] if trim_end > 0 else seq[trim_start:]

    if len(seq) >= 12:
        drop_rate = float(rng.uniform(0.05, 0.10))
        keep = [seq[0]]
        for idx in range(1, len(seq) - 1):
            if rng.random() >= drop_rate:
                keep.append(seq[idx])
        keep.append(seq[-1])
        seq = keep

    return seq


def process_one_video(args: tuple[str, str, int, float, int]) -> tuple[str, int, str | None]:
    """Stream one ISL video and write `num_augs` augmented copies to `out_dir`."""
    cv2.setNumThreads(1)
    video_path, out_dir, num_augs, target_fps, base_seed = args
    stem = Path(video_path).stem

    expected_paths = [os.path.join(out_dir, f"{stem}__aug{i:02d}.mp4") for i in range(1, num_augs + 1)]
    if all(os.path.exists(p) and os.path.getsize(p) > 10000 for p in expected_paths):
        return (stem, 0, None)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return (stem, 0, f"Failed to open {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if total_frames <= 0 or w <= 0 or h <= 0:
        return (stem, 0, f"Invalid metadata in {video_path}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    written = 0

    for aug_idx in range(1, num_augs + 1):
        seed = (abs(hash(stem)) + base_seed + aug_idx * 9973) % (2**32)
        rng = np.random.default_rng(seed)

        indices = compute_temporal_indices(total_frames, src_fps, target_fps, rng)
        if not indices:
            continue

        # Count how many times each source frame index is needed
        needed_counts: dict[int, int] = {}
        for idx in indices:
            needed_counts[idx] = needed_counts.get(idx, 0) + 1
        max_idx = max(needed_counts.keys())

        bg_f32 = generate_background(h, w, rng).astype(np.float32)

        angle = float(rng.uniform(-8.0, 8.0))
        scale = float(rng.uniform(0.93, 1.07))
        tx = float(rng.uniform(-0.04, 0.04) * w)
        ty = float(rng.uniform(-0.04, 0.04) * h)
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty

        alpha_contrast = float(rng.uniform(0.75, 1.25))
        beta_bright = float(rng.uniform(-25.0, 25.0))
        hue_shift = int(rng.integers(-8, 9))
        sat_scale = float(rng.uniform(0.80, 1.20))
        blur_ksize = int(rng.choice([3, 5])) if rng.random() < 0.40 else 0
        noise_std = float(rng.uniform(3.0, 8.5)) if rng.random() < 0.40 else 0.0
        jpeg_quality = int(rng.integers(35, 81)) if rng.random() < 0.40 else 0

        occlusion_rect = None
        if rng.random() < 0.30:
            pw = int(rng.integers(w // 14, w // 9))
            ph = int(rng.integers(h // 14, h // 9))
            corner = int(rng.integers(0, 4))
            ox1 = 10 if corner in (0, 2) else w - pw - 10
            oy1 = 10 if corner in (0, 1) else h - ph - 10
            ocol = tuple(int(c) for c in rng.integers(20, 235, size=3))
            occlusion_rect = (ox1, oy1, ox1 + pw, oy1 + ph, ocol)

        out_path = os.path.join(out_dir, f"{stem}__aug{aug_idx:02d}.mp4")
        vw = cv2.VideoWriter(out_path, fourcc, target_fps, (w, h))
        if not vw.isOpened():
            return (stem, written, f"Failed to open VideoWriter for {out_path}")

        cap = cv2.VideoCapture(video_path)
        frame_idx = 0
        while frame_idx <= max_idx:
            ret, f = cap.read()
            if not ret:
                break
            repeats = needed_counts.get(frame_idx, 0)
            if repeats > 0:
                fg_bg = replace_green_screen_and_mask_logo(f, bg_f32, morph_kernel)
                for _ in range(repeats):
                    aug_f = apply_photometric_and_geometric(
                        fg_bg,
                        M,
                        alpha_contrast,
                        beta_bright,
                        hue_shift,
                        sat_scale,
                        blur_ksize,
                        noise_std,
                        jpeg_quality,
                        occlusion_rect,
                        rng,
                    )
                    vw.write(aug_f)
            frame_idx += 1
        cap.release()
        vw.release()
        written += 1

    gc.collect()
    return (stem, written, None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Augment ISL sign-language videos.")
    parser.add_argument("--src", default="FYP-DataSet/ISL/videos", help="Source ISL videos folder")
    parser.add_argument("--dst", default="isl_argumented", help="Output folder for augmented videos")
    parser.add_argument("--num-augs", type=int, default=3, help="Augmented copies per video")
    parser.add_argument("--fps", type=float, default=25.0, help="Target FPS")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of source videos (0 = all)")
    args = parser.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    videos = sorted(
        str(p) for p in Path(args.src).iterdir() if p.is_file() and p.suffix.lower() == ".mp4"
    )
    if args.limit > 0:
        videos = videos[: args.limit]

    print(f"Found {len(videos)} ISL training videos in {args.src}. Generating {args.num_augs} augmentations each -> {args.dst}/")
    t0 = time.time()

    tasks = [(v, args.dst, args.num_augs, args.fps, args.seed) for v in videos]
    total_written = 0
    errors: list[str] = []

    if args.workers <= 1:
        for i, task in enumerate(tasks, 1):
            stem, written, err = process_one_video(task)
            total_written += written
            if err:
                errors.append(err)
            if i % 25 == 0 or i == len(tasks):
                print(f"[{i}/{len(tasks)}] written={total_written} elapsed={time.time() - t0:.1f}s")
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for i, (stem, written, err) in enumerate(ex.map(process_one_video, tasks), 1):
                total_written += written
                if err:
                    errors.append(err)
                if i % 25 == 0 or i == len(tasks):
                    print(f"[{i}/{len(tasks)}] written={total_written} elapsed={time.time() - t0:.1f}s")

    print(f"Done! Wrote {total_written} videos in {time.time() - t0:.1f}s. Errors: {len(errors)}")
    if errors:
        for e in errors[:10]:
            print("ERROR:", e)


if __name__ == "__main__":
    main()
