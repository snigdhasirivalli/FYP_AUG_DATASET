# FYP_AUG_DATASET

Augmented **Indian Sign Language (ISL)** videos generated following `Video_Augmentation_Guide.pdf` for HamNoSys attribute prediction.

## Source Dataset
The original multi-language sign-language dataset (`FYP-DataSet/`) is hosted separately at:
- https://github.com/SaiSriSatvic2005/FYP-DataSet

Notes on ISL source handling:
- `FYP-DataSet/ISL/videos/testing/` was excluded to avoid train/test data leakage.
- `FYP-DataSet/ISL/videos/Man.mp4` was skipped because the source file is unreadable (`moov atom not found`).
- **618** valid ISL training videos were augmented into **13** individual augmentation categories (**8,034** output `.mp4` videos per version, at `702×702`, `25.0 fps`).

## What Is Included in This Repo
- **`isl_argumented_white/`** (Git LFS, **5.31 GB**, **8,034** `.mp4` videos + `augmentation_manifest.csv`):
  Clean white-background versions of all 13 augmentation subfolders (soft green-excess chroma key, green-spill suppression, and top-right `RKMVERI` logo masked to white).
- **`isl_argumented/augmentation_manifest.csv`**:
  Complete 8,034-row manifest for the varied-background / original green-screen augmented set (`isl_argumented/`, 8.54 GB — kept local to stay within GitHub Free's 10 GiB LFS quota; regenerate locally with `organize_and_augment_isl.py`).
- **Scripts & guide:**
  - `Video_Augmentation_Guide.pdf` — Augmentation rules and pipeline recommendations
  - `augment_isl_white.py` — Generates the 13 white-background subfolders in `isl_argumented_white/`
  - `organize_and_augment_isl.py` — Generates the 13 subfolders in `isl_argumented/`
  - `augment_isl.py` — Earlier combined-augmentation script (3 copies per clip)

## Augmentation Subfolders (618 videos each)
| Subfolder | Filename Suffix |
| --- | --- |
| `background_replacement/` | `_ISL_aug_bg_replace.mp4` |
| `logo_masking/` | `_ISL_aug_logo_masking.mp4` |
| `brightness_contrast/` | `_ISL_aug_brightness_contrast.mp4` |
| `color_hue_saturation/` | `_ISL_aug_color_jitter.mp4` |
| `gaussian_blur/` | `_ISL_aug_gaussian_blur.mp4` |
| `compression_artefacts/` | `_ISL_aug_compression.mp4` |
| `sensor_noise/` | `_ISL_aug_sensor_noise.mp4` |
| `scale_shift/` | `_ISL_aug_scale_shift.mp4` |
| `small_rotation/` | `_ISL_aug_small_rotation.mp4` |
| `speed_change/` | `_ISL_aug_speed_change.mp4` |
| `start_end_trim/` | `_ISL_aug_start_end_trim.mp4` |
| `frame_dropout/` | `_ISL_aug_frame_dropout.mp4` |
| `occlusion_patch/` | `_ISL_aug_occlusion_patch.mp4` |

## Cloning (with Git LFS)
```bash
git lfs install
git clone https://github.com/snigdhasirivalli/FYP_AUG_DATASET.git
```

## Regenerating Locally
```bash
# White-background 13-folder set
python augment_isl_white.py --workers 1

# Varied-background / green-screen 13-folder set
python organize_and_augment_isl.py --workers 2
```
