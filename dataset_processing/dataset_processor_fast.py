"""
Fast Dataset Processor — Parallelized MediaPipe Pose Landmark Detection
========================================================================
Optimized for multi-core CPUs. Uses multiprocessing.Pool so each worker
loads MediaPipe once and processes many images through it.

Usage:
    python dataset_processor_fast.py

Hardware target: i5-13450HX (10C/16T), RTX 3050 6GB
Expected speedup: ~6-7x over the sequential notebook version.
"""

import cv2
import mediapipe as mp
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time

# ======================== CONFIGURATION ========================
INPUT_FOLDER = '../assets/dataset'
OUTPUT_BBOX_FOLDER = '../assets/keypoints_marked'
OUTPUT_DATA_FILE = '../assets/keypoints_data.csv'
MODEL_PATH = 'pose_landmarker_heavy.task'

# --- Performance tuning ---
# i5-13450HX has 10 cores (6P + 4E). Leave 2 free for OS + I/O.
NUM_WORKERS = min(8, max(1, cpu_count() - 2))
# How many images to send to each worker per batch (reduces IPC overhead)
CHUNK_SIZE = 32
# Save intermediate CSV every N processed images (crash resilience)
INTERMEDIATE_SAVE_EVERY = 5000
# JPEG output quality (lower = faster writes, smaller files)
JPEG_QUALITY = 85

# --- Detection config ---
VISIBILITY_THRESHOLD = 0.2

# Face keypoint indices to EXCLUDE from storage and annotation
FACE_LANDMARK_INDICES = set(range(0, 11))
# Required body keypoint indices — all must meet visibility threshold
REQUIRED_BODY_INDICES = set(range(11, 33))
# Body-only indices (everything except face)
BODY_LANDMARK_INDICES = sorted(REQUIRED_BODY_INDICES)

# Supported image extensions
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


# ======================== WORKER FUNCTIONS ========================
# These globals are set per-worker via the Pool initializer.
_landmarker = None
_config = None


def _init_worker(model_path, config):
    """Called once when each worker process starts. Loads MediaPipe model."""
    global _landmarker, _config
    _config = config
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        output_segmentation_masks=False,
        running_mode=vision.RunningMode.IMAGE,
    )
    _landmarker = vision.PoseLandmarker.create_from_options(options)


def _process_single_image(filename):
    """Process one image. Returns a dict of results, or None if skipped."""
    global _landmarker, _config

    input_folder = _config['input_folder']
    output_folder = _config['output_folder']
    body_indices = _config['body_indices']
    required_indices = _config['required_indices']
    vis_threshold = _config['vis_threshold']
    jpeg_quality = _config['jpeg_quality']

    img_path = os.path.join(input_folder, filename)
    image = cv2.imread(img_path)
    if image is None:
        return None

    h, w = image.shape[:2]

    # MediaPipe expects SRGB
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
    detection_result = _landmarker.detect(mp_image)

    if not detection_result.pose_landmarks:
        return None

    landmarks = detection_result.pose_landmarks[0]

    # Visibility check — early exit on first failure
    for i in required_indices:
        if landmarks[i].visibility < vis_threshold:
            return None

    # Bounding box from body-only landmarks (normalized coords → pixel coords)
    x_coords = [landmarks[i].x for i in body_indices]
    y_coords = [landmarks[i].y for i in body_indices]
    x_min, x_max = min(x_coords) * w, max(x_coords) * w
    y_min, y_max = min(y_coords) * h, max(y_coords) * h
    px = (x_max - x_min) * 0.1
    py = (y_max - y_min) * 0.1
    bbox = [
        int(max(0, x_min - px)),
        int(max(0, y_min - py)),
        int(min(w, x_max + px)),
        int(min(h, y_max + py)),
    ]

    # Draw keypoints directly on image (no .copy() needed — we only save the crop)
    for i in body_indices:
        lm = landmarks[i]
        if lm.visibility > 0.2:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(image, (cx, cy), 4, (0, 255, 0), -1)

    # Crop and save
    crop = image[bbox[1]:bbox[3], bbox[0]:bbox[2]]
    if crop.size > 0:
        cv2.imwrite(
            os.path.join(output_folder, f"crop_{filename}"),
            crop,
            [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
        )

    # Build result entry
    entry = {
        'filename': filename,
        'bbox_x1': bbox[0], 'bbox_y1': bbox[1],
        'bbox_x2': bbox[2], 'bbox_y2': bbox[3],
    }
    for i in body_indices:
        lm = landmarks[i]
        entry[f'lm{i}_x'] = lm.x
        entry[f'lm{i}_y'] = lm.y
        entry[f'lm{i}_z'] = lm.z
        entry[f'lm{i}_v'] = lm.visibility

    return entry


# ======================== MAIN ========================
if __name__ == '__main__':
    os.makedirs(OUTPUT_BBOX_FOLDER, exist_ok=True)

    # Collect image files
    image_files = sorted([
        f for f in os.listdir(INPUT_FOLDER)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
    ])

    total = len(image_files)
    if total == 0:
        print(f"No images found in {INPUT_FOLDER}")
        exit(1)

    print(f"{'='*60}")
    print(f"  Fast Dataset Processor")
    print(f"{'='*60}")
    print(f"  Images found : {total:,}")
    print(f"  Workers      : {NUM_WORKERS}")
    print(f"  Model        : {MODEL_PATH}")
    print(f"  Input        : {os.path.abspath(INPUT_FOLDER)}")
    print(f"  Output       : {os.path.abspath(OUTPUT_BBOX_FOLDER)}")
    print(f"  CSV          : {os.path.abspath(OUTPUT_DATA_FILE)}")
    print(f"{'='*60}\n")

    config = {
        'input_folder': os.path.abspath(INPUT_FOLDER),
        'output_folder': os.path.abspath(OUTPUT_BBOX_FOLDER),
        'body_indices': BODY_LANDMARK_INDICES,
        'required_indices': list(REQUIRED_BODY_INDICES),
        'vis_threshold': VISIBILITY_THRESHOLD,
        'jpeg_quality': JPEG_QUALITY,
    }

    model_abs_path = os.path.abspath(MODEL_PATH)
    start_time = time.time()
    all_data = []
    skipped = 0
    processed_count = 0

    with Pool(
        processes=NUM_WORKERS,
        initializer=_init_worker,
        initargs=(model_abs_path, config),
    ) as pool:
        for result in tqdm(
            pool.imap_unordered(_process_single_image, image_files, chunksize=CHUNK_SIZE),
            total=total,
            desc="Processing",
            unit="img",
            smoothing=0.05,
        ):
            processed_count += 1
            if result is None:
                skipped += 1
            else:
                all_data.append(result)

            # Intermediate save for crash resilience
            if INTERMEDIATE_SAVE_EVERY > 0 and processed_count % INTERMEDIATE_SAVE_EVERY == 0:
                pd.DataFrame(all_data).to_csv(OUTPUT_DATA_FILE, index=False)

    elapsed = time.time() - start_time

    # Final save
    df = pd.DataFrame(all_data)
    df.to_csv(OUTPUT_DATA_FILE, index=False)

    print(f"\n{'='*60}")
    print(f"  DONE in {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"  Speed   : {total/elapsed:.1f} images/sec")
    print(f"  Saved   : {len(all_data):,} images")
    print(f"  Skipped : {skipped:,} images")
    print(f"  CSV     : {OUTPUT_DATA_FILE}")
    if len(df) > 0:
        print(f"  Columns : {len(df.columns)}")
    print(f"{'='*60}")
