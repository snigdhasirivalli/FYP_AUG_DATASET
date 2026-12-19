"""
ISL White-Background Video Augmentation & Organization Pipeline
Writes all 13 individual augmentation subfolders + augmentation_manifest.csv
into isl_argumented_white/ while keeping isl_argumented/ untouched.

Designed for low memory usage (reused float32 buffers, keys each unique sampled
frame to pure white ONCE per video, streams directly to VideoWriter).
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

# (subfolder_name, filename_tag) — matches isl_argumented/ and GSL/DGS structure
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


class WhiteKeyer:
    """Reusable low-memory green-screen keyer producing pure white (255,255,255) backgrounds."""

    def __init__(self, h: int, w: int, logo_y_ref: int = 135, logo_x_ref: int = 560) -> None:
        self.h = h
        self.w = w
        self.logo_y = int(round(h * (logo_y_ref / 702.0)))
        self.logo_x = int(round(w * (logo_x_ref / 702.0)))
        # Preallocated float32 scratch buffers to avoid repeated allocations
        self.b = np.empty((h, w), dtype=np.float32)
        self.g = np.empty((h, w), dtype=np.float32)
        self.r = np.empty((h, w), dtype=np.float32)
        self.tmp1 = np.empty((h, w), dtype=np.float32)
        self.tmp2 = np.empty((h, w), dtype=np.float32)
        self.alpha = np.empty((h, w), dtype=np.float32)
        self.inv = np.empty((h, w), dtype=np.float32)
        self.hard = np.empty((h, w), dtype=np.uint8)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def key(self, frame: np.ndarray) -> np.ndarray:
        """Return a new uint8 BGR frame with green screen and logo replaced by white."""
        np.copyto(self.b, frame[:, :, 0], casting="unsafe")
        np.copyto(self.g, frame[:, :, 1], casting="unsafe")
        np.copyto(self.r, frame[:, :, 2], casting="unsafe")

        # g_excess = min(g - r, g - b)
        np.subtract(self.g, self.r, out=self.tmp1)
        np.subtract(self.g, self.b, out=self.tmp2)
        np.minimum(self.tmp1, self.tmp2, out=self.tmp1)

        # alpha_ex = clip((g_excess - 16) / 28, 0, 1)
        self.tmp1 -= 16.0
        self.tmp1 *= (1.0 / 28.0)
        np.clip(self.tmp1, 0.0, 1.0, out=self.tmp1)

        # alpha_g = clip((g - 110) / 40, 0, 1)
        np.subtract(self.g, 110.0, out=self.tmp2)
        self.tmp2 *= (1.0 / 40.0)
        np.clip(self.tmp2, 0.0, 1.0, out=self.tmp2)

        np.multiply(self.tmp1, self.tmp2, out=self.alpha)

        # Mask top-right RKMVERI logo completely
        self.alpha[0 : self.logo_y, self.logo_x :] = 1.0

        # Smooth 3x3 feather for clean anti-aliased edges, re-pin logo to 1.0
        cv2.GaussianBlur(self.alpha, (3, 3), 0, dst=self.alpha)
        self.alpha[0 : self.logo_y, self.logo_x :] = 1.0

        # Remove tiny isolated specks (< 25 px) inside foreground
        np.greater(self.alpha, 0.5, out=self.hard)
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(self.hard, connectivity=8)
        if num_l > 2:
            small_mask = np.zeros(num_l, dtype=bool)
            areas = stats[:, cv2.CC_STAT_AREA]
            small_mask[1:] = areas[1:] < 25
            if np.any(small_mask):
                self.alpha[small_mask[labels]] = 0.0

        # Despill green: cap g at max(r, b) to kill green halo without pink tint
        np.maximum(self.r, self.b, out=self.tmp1)
        np.minimum(self.g, self.tmp1, out=self.g)

        # Composite over pure white (255, 255, 255): out = fg * (1 - alpha) + 255 * alpha
        np.subtract(1.0, self.alpha, out=self.inv)
        np.multiply(self.alpha, 255.0, out=self.tmp2)

        out = np.empty_like(frame)

        np.multiply(self.b, self.inv, out=self.tmp1)
        self.tmp1 += self.tmp2
        np.clip(self.tmp1, 0.0, 255.0, out=self.tmp1)
        out[:, :, 0] = self.tmp1

        np.multiply(self.g, self.inv, out=self.tmp1)
        self.tmp1 += self.tmp2
        np.clip(self.tmp1, 0.0, 255.0, out=self.tmp1)
        out[:, :, 1] = self.tmp1

        np.multiply(self.r, self.inv, out=self.tmp1)
        self.tmp1 += self.tmp2
        np.clip(self.tmp1, 0.0, 255.0, out=self.tmp1)
        out[:, :, 2] = self.tmp1

        return out


def make_manifest_row(
    fname: str, orig_name: str, gloss: str, subfolder: str, fps: float, w: int, h: int, path: str
) -> dict[str, str | int | float]:
    return {
        "video_file": fname,
        "original_video": orig_name,
        "gloss": gloss,
        "augmentation_type": subfolder,
        "subfolder": subfolder,
        "fps": fps,
        "width": w,
        "height": h,
        "file_path": path,
    }


def process_one_video(
    args: tuple[str, str, float, int, dict[str, str]]
) -> tuple[str, list[dict[str, str | int | float]], str | None]:
    """Generate all 13 white-background augmented videos for one ISL source clip."""
    cv2.setNumThreads(1)
    video_path, out_root, target_fps, base_seed, gloss_map = args
    orig_name = Path(video_path).name
    stem = Path(video_path).stem
    gloss = gloss_map.get(stem.lower(), stem)

    # Fast resume check: skip decoding if all 13 outputs already exist (>10 KB)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return (stem, [], f"Failed to open {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    all_exist = total_frames > 0 and w > 0 and h > 0
    if all_exist:
        for subfolder, tag in AUG_SPECS:
            p = os.path.join(out_root, subfolder, f"{stem}_ISL_aug_{tag}.mp4")
            if not (os.path.exists(p) and os.path.getsize(p) > 10000):
                all_exist = False
                break

    if all_exist:
        cap.release()
        rows = [
            make_manifest_row(
                f"{stem}_ISL_aug_{tag}.mp4",
                orig_name,
                gloss,
                subfolder,
                target_fps,
                w,
                h,
                os.path.join(out_root, subfolder, f"{stem}_ISL_aug_{tag}.mp4"),
            )
            for subfolder, tag in AUG_SPECS
        ]
        return (stem, rows, None)

    seed = (abs(hash(stem)) + base_seed) % (2**32)
    rng = np.random.default_rng(seed)

    # Compute target frame indices first using reported frame count; adjust if actual read differs
    if total_frames <= 0:
        # Rare fallback: count frames sequentially
        raw_frames: list[np.ndarray] = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            raw_frames.append(frame)
        cap.release()
        if not raw_frames:
            return (stem, [], f"No frames in {video_path}")
        n_src = len(raw_frames)
        duration = n_src / max(src_fps, 1.0)
        base_count = max(8, int(round(duration * target_fps)))
        base_indices = np.linspace(0, n_src - 1, base_count).round().astype(int).tolist()
        speed = float(rng.choice([rng.uniform(0.80, 0.92), rng.uniform(1.08, 1.20)]))
        spd_count = max(8, int(round((duration / speed) * target_fps)))
        spd_indices = np.linspace(0, n_src - 1, spd_count).round().astype(int).tolist()
        needed = set(base_indices) | set(spd_indices)
        keyer = WhiteKeyer(h, w)
        keyed_map: dict[int, np.ndarray] = {i: keyer.key(raw_frames[i]) for i in needed}
        del raw_frames, keyer
    else:
        n_src = total_frames
        duration = n_src / max(src_fps, 1.0)
        base_count = max(8, int(round(duration * target_fps)))
        base_indices = np.linspace(0, n_src - 1, base_count).round().astype(int).tolist()
        speed = float(rng.choice([rng.uniform(0.80, 0.92), rng.uniform(1.08, 1.20)]))
        spd_count = max(8, int(round((duration / speed) * target_fps)))
        spd_indices = np.linspace(0, n_src - 1, spd_count).round().astype(int).tolist()
        needed = set(base_indices) | set(spd_indices)
        max_idx = max(needed)

        keyer = WhiteKeyer(h, w)
        keyed_map = {}
        idx = 0
        while idx <= max_idx:
            ret, frame = cap.read()
            if not ret:
                break
            if idx in needed:
                keyed_map[idx] = keyer.key(frame)
            idx += 1
        cap.release()
        del keyer

        if not keyed_map:
            return (stem, [], f"No readable frames in {video_path}")
        if idx <= max_idx:
            # Clamp indices if video reported slightly more frames than actually decoded
            last_valid = max(keyed_map.keys())
            base_indices = [min(i, last_valid) for i in base_indices]
            spd_indices = [min(i, last_valid) for i in spd_indices]

    # Map indices to keyed frames (missing keys fallback to nearest decoded key)
    sorted_keys = sorted(keyed_map.keys())

    def fetch(i: int) -> np.ndarray:
        if i in keyed_map:
            return keyed_map[i]
        # Nearest key fallback
        return keyed_map[min(sorted_keys, key=lambda k: abs(k - i))]

    base_frames = [fetch(i) for i in base_indices]
    spd_frames = [fetch(i) for i in spd_indices]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    manifest_rows: list[dict[str, str | int | float]] = []

    for subfolder, tag in AUG_SPECS:
        fname = f"{stem}_ISL_aug_{tag}.mp4"
        out_path = os.path.join(out_root, subfolder, fname)

        if os.path.exists(out_path) and os.path.getsize(out_path) > 10000:
            manifest_rows.append(
                make_manifest_row(fname, orig_name, gloss, subfolder, target_fps, w, h, out_path)
            )
            continue

        vw = cv2.VideoWriter(out_path, fourcc, target_fps, (w, h))
        if not vw.isOpened():
            continue

        if subfolder in ("background_replacement", "logo_masking"):
            for f in base_frames:
                vw.write(f)

        elif subfolder == "brightness_contrast":
            alpha = float(rng.uniform(0.75, 1.25))
            beta = float(rng.uniform(-25.0, 25.0))
            for f in base_frames:
                vw.write(cv2.convertScaleAbs(f, alpha=alpha, beta=beta))

        elif subfolder == "color_hue_saturation":
            hue_shift = int(rng.integers(-8, 9))
            sat_scale = float(rng.uniform(0.80, 1.20))
            h_lut = ((np.arange(256, dtype=np.int16) + hue_shift) % 180).astype(np.uint8)
            s_lut = np.clip(np.arange(256, dtype=np.float32) * sat_scale, 0, 255).astype(np.uint8)
            v_lut = np.arange(256, dtype=np.uint8)
            lut3 = np.dstack([h_lut, s_lut, v_lut]).reshape(256, 1, 3)
            hsv_buf = np.empty((h, w, 3), dtype=np.uint8)
            bgr_buf = np.empty((h, w, 3), dtype=np.uint8)
            for f in base_frames:
                cv2.cvtColor(f, cv2.COLOR_BGR2HSV, dst=hsv_buf)
                cv2.LUT(hsv_buf, lut3, dst=hsv_buf)
                cv2.cvtColor(hsv_buf, cv2.COLOR_HSV2BGR, dst=bgr_buf)
                vw.write(bgr_buf)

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
            cv2.setRNGSeed(int(rng.integers(1, 2**31 - 1)))
            noise_i16 = np.empty((h, w, 3), dtype=np.int16)
            frame_i16 = np.empty((h, w, 3), dtype=np.int16)
            out_u8 = np.empty((h, w, 3), dtype=np.uint8)
            for f in base_frames:
                cv2.randn(noise_i16, (0.0, 0.0, 0.0), (std, std, std))
                np.copyto(frame_i16, f, casting="unsafe")
                cv2.add(frame_i16, noise_i16, dst=frame_i16)
                np.clip(frame_i16, 0, 255, out=frame_i16)
                np.copyto(out_u8, frame_i16, casting="unsafe")
                vw.write(out_u8)

        elif subfolder == "scale_shift":
            scale = float(rng.uniform(0.92, 1.08))
            tx = float(rng.uniform(-0.05, 0.05) * w)
            ty = float(rng.uniform(-0.05, 0.05) * h)
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, scale)
            M[0, 2] += tx
            M[1, 2] += ty
            for f in base_frames:
                vw.write(
                    cv2.warpAffine(f, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                )

        elif subfolder == "small_rotation":
            angle = float(rng.choice([-1.0, 1.0]) * rng.uniform(3.0, 9.0))
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            for f in base_frames:
                vw.write(
                    cv2.warpAffine(f, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                )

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
        manifest_rows.append(
            make_manifest_row(fname, orig_name, gloss, subfolder, target_fps, w, h, out_path)
        )

    del keyed_map, base_frames, spd_frames
    gc.collect()
    return (stem, manifest_rows, None)


def write_manifest_from_disk(out_root: str, target_fps: float, gloss_map: dict[str, str]) -> int:
    """Scan all 13 subfolders in out_root and write augmentation_manifest.csv accurately."""
    rows: list[dict[str, str | int | float]] = []
    for subfolder, tag in AUG_SPECS:
        suffix = f"_ISL_aug_{tag}.mp4"
        subdir = os.path.join(out_root, subfolder)
        if not os.path.isdir(subdir):
            continue
        for p in sorted(Path(subdir).glob("*.mp4")):
            if p.stat().st_size < 10000:
                continue
            fname = p.name
            stem = fname[: -len(suffix)] if fname.endswith(suffix) else p.stem
            rows.append(
                make_manifest_row(
                    fname,
                    f"{stem}.mp4",
                    gloss_map.get(stem.lower(), stem),
                    subfolder,
                    target_fps,
                    702,
                    702,
                    os.path.join(out_root, subfolder, fname),
                )
            )
    manifest_path = os.path.join(out_root, "augmentation_manifest.csv")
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
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate 13 white-background ISL augmentation folders."
    )
    parser.add_argument("--src", default="FYP-DataSet/ISL/videos", help="Source ISL videos folder")
    parser.add_argument("--dst", default="isl_argumented_white", help="Output root folder")
    parser.add_argument(
        "--labels", default="FYP-DataSet/ISL/isl_ground_truth_labels.csv", help="Ground truth CSV"
    )
    parser.add_argument("--fps", type=float, default=25.0, help="Target FPS")
    parser.add_argument("--workers", type=int, default=1, help="Worker threads (keep low if RAM is tight)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on source videos (0 = all)")
    parser.add_argument("--max-new", type=int, default=0, help="Stop after processing N incomplete videos (0 = all)")
    parser.add_argument("--manifest-only", action="store_true", help="Only rebuild augmentation_manifest.csv from disk")
    args = parser.parse_args()

    for subfolder, _ in AUG_SPECS:
        os.makedirs(os.path.join(args.dst, subfolder), exist_ok=True)

    gloss_map = load_gloss_map(args.labels)

    if args.manifest_only:
        n = write_manifest_from_disk(args.dst, args.fps, gloss_map)
        print(f"Rebuilt manifest with {n} rows at {os.path.join(args.dst, 'augmentation_manifest.csv')}")
        return

    videos = sorted(
        str(p) for p in Path(args.src).iterdir() if p.is_file() and p.suffix.lower() == ".mp4"
    )
    if args.limit > 0:
        videos = videos[: args.limit]

    # Filter to videos missing any of the 13 outputs when --max-new is used
    if args.max_new > 0:
        pending = []
        for v in videos:
            stem = Path(v).stem
            if any(
                not (
                    os.path.exists(os.path.join(args.dst, sub, f"{stem}_ISL_aug_{tag}.mp4"))
                    and os.path.getsize(os.path.join(args.dst, sub, f"{stem}_ISL_aug_{tag}.mp4")) > 10000
                )
                for sub, tag in AUG_SPECS
            ):
                pending.append(v)
        print(f"Pending source videos: {len(pending)} (processing up to {args.max_new})")
        videos = pending[: args.max_new]

    if not videos:
        print("No pending videos to process.")
        return

    print(
        f"Processing {len(videos)} ISL videos (white background) -> "
        f"{len(AUG_SPECS)} augmentation folders in {args.dst}/ (workers={args.workers})"
    )
    t0 = time.time()

    tasks = [(v, args.dst, args.fps, args.seed, gloss_map) for v in videos]
    written_total = 0
    errors: list[str] = []

    if args.workers <= 1:
        for i, task in enumerate(tasks, 1):
            stem, rows, err = process_one_video(task)
            written_total += len(rows)
            if err:
                errors.append(err)
            if i % 10 == 0 or i == len(tasks):
                print(
                    f"[{i}/{len(tasks)}] videos_written={written_total} elapsed={time.time() - t0:.1f}s"
                )
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for i, (stem, rows, err) in enumerate(ex.map(process_one_video, tasks), 1):
                written_total += len(rows)
                if err:
                    errors.append(err)
                if i % 10 == 0 or i == len(tasks):
                    print(
                        f"[{i}/{len(tasks)}] videos_written={written_total} elapsed={time.time() - t0:.1f}s"
                    )

    if args.max_new == 0:
        n = write_manifest_from_disk(args.dst, args.fps, gloss_map)
        print(f"Manifest updated with {n} rows.")

    print(
        f"Done! Processed {len(tasks)} source videos ({written_total} outputs) in "
        f"{time.time() - t0:.1f}s. Errors: {len(errors)}"
    )
    for e in errors[:10]:
        print("ERROR:", e)


if __name__ == "__main__":
    main()
