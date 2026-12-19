"""
ISL Video Augmentation & Organization Pipeline (13 Individual Augmentation Folders)
Matches the GSL/DGS structure and Video_Augmentation_Guide.pdf:
  isl_argumented/
    background_replacement/<Stem>_ISL_aug_bg_replace.mp4
    logo_masking/<Stem>_ISL_aug_logo_masking.mp4
    brightness_contrast/<Stem>_ISL_aug_brightness_contrast.mp4
    color_hue_saturation/<Stem>_ISL_aug_color_jitter.mp4
    gaussian_blur/<Stem>_ISL_aug_gaussian_blur.mp4
    compression_artefacts/<Stem>_ISL_aug_compression.mp4
    sensor_noise/<Stem>_ISL_aug_sensor_noise.mp4
    scale_shift/<Stem>_ISL_aug_scale_shift.mp4
    small_rotation/<Stem>_ISL_aug_small_rotation.mp4
    speed_change/<Stem>_ISL_aug_speed_change.mp4
    start_end_trim/<Stem>_ISL_aug_start_end_trim.mp4
    frame_dropout/<Stem>_ISL_aug_frame_dropout.mp4
    occlusion_patch/<Stem>_ISL_aug_occlusion_patch.mp4
    augmentation_manifest.csv
"""

import argparse
import concurrent.futures
import csv
import gc
import os
from pathlib import Path
import time

import cv2
import numpy as np

# (subfolder_name, filename_tag)
AUG_SPECS: list[tuple[str, str]] = [
    ("background_replacement", "bg_replace"),
    ("logo_masking", "logo_masking"),
    ("brightness_contrast", "brightness_contrast"),
    ("color_hue_saturation", "color_jitter"),
    ("gaussian_blur", "gaussian_blur"),
    ("compression_artefacts", "compression"),
    ("sensor_noise", "sensor_noise"),
    ("scale_shift", "scale_shift"),
    ("small_rotation", "small_rotation"),
    ("speed_change", "speed_change"),
    ("start_end_trim", "start_end_trim"),
    ("frame_dropout", "frame_dropout"),
    ("occlusion_patch", "occlusion_patch"),
]


def load_gloss_map(csv_path: str) -> dict[str, str]:
    """Load video_file -> gloss mapping from isl_ground_truth_labels.csv if available."""
    mapping: dict[str, str] = {}
    if not os.path.exists(csv_path):
        return mapping
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            vf = row.get("video_file", "").strip()
            gl = row.get("gloss", "").strip()
            if vf:
                mapping[Path(vf).stem.lower()] = gl
    return mapping


def generate_background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a synthetic non-green background (solid, gradient, texture, or room-like)."""
    bg_type = rng.choice(["solid", "gradient", "texture", "roomshelf"])

    if bg_type == "solid":
        while True:
            color = rng.integers(25, 230, size=(1, 1, 3), dtype=np.uint8)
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
        return np.clip(c1 * (1.0 - t) + c2 * t, 0, 255).astype(np.uint8)

    if bg_type == "texture":
        small_h, small_w = max(8, h // 32), max(8, w // 32)
        noise = rng.integers(20, 235, size=(small_h, small_w, 3), dtype=np.uint8)
        bg = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
        return cv2.GaussianBlur(bg, (31, 31), 0)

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
    return cv2.GaussianBlur(bg, (25, 25), 0)


def apply_bg_replace(
    frame: np.ndarray,
    bg_f32: np.ndarray,
    morph_kernel: np.ndarray,
    logo_y: int,
    logo_x: int,
) -> np.ndarray:
    """Chroma-key green screen, mask top-right logo, and composite onto bg_f32."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv, np.array([30, 50, 50], dtype=np.uint8), np.array([88, 255, 255], dtype=np.uint8)
    )
    mask[0:logo_y, logo_x:frame.shape[1]] = 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, morph_kernel, iterations=1)
    mask = cv2.dilate(mask, morph_kernel, iterations=1)
    alpha = cv2.GaussianBlur(mask.astype(np.float32) * (1.0 / 255.0), (5, 5), 0)[..., None]
    out = frame.astype(np.float32) * (1.0 - alpha) + bg_f32 * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_logo_masking(frame: np.ndarray, logo_y: int, logo_x: int) -> np.ndarray:
    """Mask the top-right RKMVERI logo by filling with median nearby green-screen colour."""
    out = frame.copy()
    # Sample surrounding green-screen strip just below/left of the logo
    sample_patch = out[logo_y : min(out.shape[0], logo_y + 20), logo_x:out.shape[1]]
    if sample_patch.size > 0:
        fill_col = np.median(sample_patch.reshape(-1, 3), axis=0).astype(np.uint8)
    else:
        fill_col = np.array([85, 240, 165], dtype=np.uint8)
    out[0:logo_y, logo_x:out.shape[1]] = fill_col
    return out


def write_video(path: str, frames: list[np.ndarray], fps: float, w: int, h: int) -> bool:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(path, fourcc, fps, (w, h))
    if not vw.isOpened():
        return False
    for f in frames:
        vw.write(f)
    vw.release()
    return True


def process_one_video(
    args: tuple[str, str, float, int, dict[str, str]]
) -> tuple[str, list[dict[str, str | int | float]], str | None]:
    """Generate all 13 individual augmentation videos for one ISL source clip."""
    cv2.setNumThreads(1)
    video_path, out_root, target_fps, base_seed, gloss_map = args
    stem = Path(video_path).stem
    gloss = gloss_map.get(stem.lower(), stem)

    # Check if all 13 outputs already exist
    all_exist = True
    for subfolder, tag in AUG_SPECS:
        p = os.path.join(out_root, subfolder, f"{stem}_ISL_aug_{tag}.mp4")
        if not (os.path.exists(p) and os.path.getsize(p) > 10000):
            all_exist = False
            break

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return (stem, [], f"Failed to open {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if all_exist and total_frames > 0:
        cap.release()
        rows = []
        for subfolder, tag in AUG_SPECS:
            fname = f"{stem}_ISL_aug_{tag}.mp4"
            p = os.path.join(out_root, subfolder, fname)
            rows.append({
                "video_file": fname,
                "original_video": Path(video_path).name,
                "gloss": gloss,
                "augmentation_type": subfolder,
                "subfolder": subfolder,
                "fps": target_fps,
                "width": w,
                "height": h,
                "file_path": p,
            })
        return (stem, rows, None)

    all_frames: dict[int, np.ndarray] = {}
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        all_frames[idx] = frame
        idx += 1
    cap.release()

    if not all_frames:
        return (stem, [], f"No frames in {video_path}")

    n_src = idx
    duration = n_src / max(src_fps, 1.0)
    base_count = max(8, int(round(duration * target_fps)))
    base_indices = np.linspace(0, n_src - 1, base_count).round().astype(int).tolist()

    seed = (abs(hash(stem)) + base_seed) % (2**32)
    rng = np.random.default_rng(seed)

    speed = float(rng.choice([rng.uniform(0.80, 0.92), rng.uniform(1.08, 1.20)]))
    spd_count = max(8, int(round((duration / speed) * target_fps)))
    spd_idx = np.linspace(0, n_src - 1, spd_count).round().astype(int).tolist()

    keep_set = set(base_indices) | set(spd_idx)
    for k in list(all_frames.keys()):
        if k not in keep_set:
            del all_frames[k]

    base_frames = [all_frames[i] for i in base_indices]
    spd_frames = [all_frames[i] for i in spd_idx]
    del all_frames

    logo_y = int(round(h * (135.0 / 702.0)))
    logo_x = int(round(w * (560.0 / 702.0)))
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    manifest_rows: list[dict[str, str | int | float]] = []

    for subfolder, tag in AUG_SPECS:
        fname = f"{stem}_ISL_aug_{tag}.mp4"
        out_path = os.path.join(out_root, subfolder, fname)

        if os.path.exists(out_path) and os.path.getsize(out_path) > 10000:
            manifest_rows.append({
                "video_file": fname,
                "original_video": Path(video_path).name,
                "gloss": gloss,
                "augmentation_type": subfolder,
                "subfolder": subfolder,
                "fps": target_fps,
                "width": w,
                "height": h,
                "file_path": out_path,
            })
            continue

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(out_path, fourcc, target_fps, (w, h))
        if not vw.isOpened():
            continue

        if subfolder == "background_replacement":
            bg_f32 = generate_background(h, w, rng).astype(np.float32)
            for f in base_frames:
                vw.write(apply_bg_replace(f, bg_f32, morph_kernel, logo_y, logo_x))

        elif subfolder == "logo_masking":
            for f in base_frames:
                vw.write(apply_logo_masking(f, logo_y, logo_x))

        elif subfolder == "brightness_contrast":
            alpha = float(rng.uniform(0.75, 1.25))
            beta = float(rng.uniform(-25.0, 25.0))
            for f in base_frames:
                vw.write(cv2.convertScaleAbs(f, alpha=alpha, beta=beta))

        elif subfolder == "color_hue_saturation":
            hue_shift = int(rng.integers(-8, 9))
            sat_scale = float(rng.uniform(0.80, 1.20))
            for f in base_frames:
                hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV).astype(np.int16)
                hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift) % 180
                hsv[:, :, 1] = np.clip(hsv[:, :, 1].astype(np.float32) * sat_scale, 0, 255).astype(np.int16)
                vw.write(cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR))

        elif subfolder == "gaussian_blur":
            k = int(rng.choice([3, 5, 7]))
            for f in base_frames:
                vw.write(cv2.GaussianBlur(f, (k, k), 0))

        elif subfolder == "compression_artefacts":
            q = int(rng.integers(30, 75))
            for f in base_frames:
                ok, enc = cv2.imencode(".jpg", f, [int(cv2.IMWRITE_JPEG_QUALITY), q])
                vw.write(cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else f)

        elif subfolder == "sensor_noise":
            std = float(rng.uniform(5.0, 12.0))
            for f in base_frames:
                noise = rng.normal(0.0, std, f.shape).astype(np.float32)
                vw.write(np.clip(f.astype(np.float32) + noise, 0, 255).astype(np.uint8))

        elif subfolder == "scale_shift":
            scale = float(rng.uniform(0.92, 1.08))
            tx = float(rng.uniform(-0.05, 0.05) * w)
            ty = float(rng.uniform(-0.05, 0.05) * h)
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, scale)
            M[0, 2] += tx
            M[1, 2] += ty
            for f in base_frames:
                vw.write(cv2.warpAffine(f, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))

        elif subfolder == "small_rotation":
            angle = float(rng.choice([-1.0, 1.0]) * rng.uniform(3.0, 9.0))
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            for f in base_frames:
                vw.write(cv2.warpAffine(f, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))

        elif subfolder == "speed_change":
            for f in spd_frames:
                vw.write(f)

        elif subfolder == "start_end_trim":
            if len(base_frames) >= 16:
                max_trim = max(2, min(5, len(base_frames) // 10))
                ts = int(rng.integers(1, max_trim + 1))
                te = int(rng.integers(1, max_trim + 1))
                trimmed = base_frames[ts:-te]
            else:
                trimmed = base_frames
            for f in trimmed:
                vw.write(f)

        elif subfolder == "frame_dropout":
            if len(base_frames) >= 12:
                drop_rate = float(rng.uniform(0.06, 0.10))
                vw.write(base_frames[0])
                for idx_f in range(1, len(base_frames) - 1):
                    if rng.random() >= drop_rate:
                        vw.write(base_frames[idx_f])
                vw.write(base_frames[-1])
            else:
                for f in base_frames:
                    vw.write(f)

        elif subfolder == "occlusion_patch":
            pw = int(rng.integers(w // 12, w // 8))
            ph = int(rng.integers(h // 12, h // 8))
            corner = int(rng.integers(0, 4))
            ox1 = 12 if corner in (0, 2) else w - pw - 12
            oy1 = 12 if corner in (0, 1) else h - ph - 12
            ocol = tuple(int(c) for c in rng.integers(20, 235, size=3))
            for f in base_frames:
                fc = f.copy()
                cv2.rectangle(fc, (ox1, oy1), (ox1 + pw, oy1 + ph), ocol, -1)
                vw.write(fc)

        vw.release()
        manifest_rows.append({
            "video_file": fname,
            "original_video": Path(video_path).name,
            "gloss": gloss,
            "augmentation_type": subfolder,
            "subfolder": subfolder,
            "fps": target_fps,
            "width": w,
            "height": h,
            "file_path": out_path,
        })

    del base_frames, spd_frames
    gc.collect()
    return (stem, manifest_rows, None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 13 individual ISL augmentation folders.")
    parser.add_argument("--src", default="FYP-DataSet/ISL/videos", help="Source ISL videos folder")
    parser.add_argument("--dst", default="isl_argumented", help="Output root folder")
    parser.add_argument("--labels", default="FYP-DataSet/ISL/isl_ground_truth_labels.csv", help="Ground truth CSV")
    parser.add_argument("--fps", type=float, default=25.0, help="Target FPS")
    parser.add_argument("--workers", type=int, default=4, help="Worker threads")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on source videos (0 = all)")
    args = parser.parse_args()

    for subfolder, _ in AUG_SPECS:
        os.makedirs(os.path.join(args.dst, subfolder), exist_ok=True)

    gloss_map = load_gloss_map(args.labels)
    videos = sorted(
        str(p) for p in Path(args.src).iterdir() if p.is_file() and p.suffix.lower() == ".mp4"
    )
    if args.limit > 0:
        videos = videos[: args.limit]

    print(f"Processing {len(videos)} ISL videos -> {len(AUG_SPECS)} augmentation folders in {args.dst}/")
    t0 = time.time()

    tasks = [(v, args.dst, args.fps, args.seed, gloss_map) for v in videos]
    all_rows: list[dict[str, str | int | float]] = []
    errors: list[str] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, (stem, rows, err) in enumerate(ex.map(process_one_video, tasks), 1):
            all_rows.extend(rows)
            if err:
                errors.append(err)
            if i % 25 == 0 or i == len(tasks):
                print(f"[{i}/{len(tasks)}] videos_written={len(all_rows)} elapsed={time.time() - t0:.1f}s")

    manifest_path = os.path.join(args.dst, "augmentation_manifest.csv")
    fieldnames = [
        "video_file",
        "original_video",
        "gloss",
        "augmentation_type",
        "subfolder",
        "fps",
        "width",
        "height",
        "file_path",
    ]
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Done! Wrote {len(all_rows)} augmented videos and manifest at {manifest_path} in {time.time() - t0:.1f}s. Errors: {len(errors)}")
    for e in errors[:10]:
        print("ERROR:", e)


if __name__ == "__main__":
    main()
