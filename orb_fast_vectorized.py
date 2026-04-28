import importlib.util
import time
from pathlib import Path

import cv2
import numpy as np


def _load_reference_orb():
    base_dir = Path(__file__).resolve().parent
    candidates = [
        base_dir / "ref" / "ORB.py",
        base_dir / "ORB.py",
    ]
    orb_path = next((path for path in candidates if path.exists()), None)
    if orb_path is None:
        raise ImportError(
            "Unable to locate reference ORB module. Expected one of: "
            + ", ".join(str(path) for path in candidates)
        )
    spec = importlib.util.spec_from_file_location("orb_reference", orb_path)
    module = importlib.util.module_from_spec(spec)
    if spec.loader is None:
        raise ImportError(f"Unable to load reference ORB module from {orb_path}")
    spec.loader.exec_module(module)
    return module


ORB_REF = _load_reference_orb()

HARRIS_SCORE = ORB_REF.HARRIS_SCORE
FAST_SCORE = ORB_REF.FAST_SCORE
HARRIS_K = ORB_REF.HARRIS_K
DESCRIPTOR_SIZE = ORB_REF.DESCRIPTOR_SIZE

FAST_RING_OFFSETS = np.array([
    [0, 3], [1, 3], [2, 2], [3, 1],
    [3, 0], [3, -1], [2, -2], [1, -3],
    [0, -3], [-1, -3], [-2, -2], [-3, -1],
    [-3, 0], [-3, 1], [-2, 2], [-1, 3], 
], dtype=np.int32)

FAST_RADIUS = 3
FAST_ARC_LENGTH = 9
FAST_NMS_SIZE = 7.0

PRETEST_PAIRS = (
    (0, 8),
    (2, 10),
    (4, 12),
    (6, 14),
    (1, 9),
    (3, 11),
    (5, 13),
    (7, 15),
)


def _stack_fast_ring(img):
    h, w = img.shape[:2]
    if h < 2 * FAST_RADIUS + 1 or w < 2 * FAST_RADIUS + 1:
        return np.empty((0, 0), dtype=np.int16), np.empty((16, 0, 0), dtype=np.int16)

    center = img[FAST_RADIUS:h - FAST_RADIUS, FAST_RADIUS:w - FAST_RADIUS].astype(np.int16)
    ring = np.stack([
        img[
            FAST_RADIUS + dy:h - FAST_RADIUS + dy,
            FAST_RADIUS + dx:w - FAST_RADIUS + dx,
        ]
        for dx, dy in FAST_RING_OFFSETS
    ], axis=0).astype(np.int16)
    print(f"center shape: {center.shape}")
    print(f"ring shape: {ring.shape}")
    return center, ring


def _fast_pretest(bright_mask, dark_mask):
    bright_seed = np.ones(bright_mask.shape[1:], dtype=bool)
    dark_seed = np.ones(dark_mask.shape[1:], dtype=bool)

    for a, b in PRETEST_PAIRS:
        bright_seed &= bright_mask[a] | bright_mask[b]
        dark_seed &= dark_mask[a] | dark_mask[b]

    return bright_seed, dark_seed


def _window_sums(mask, arc_length):
    extended = np.concatenate([mask, mask[:arc_length - 1]], axis=0).astype(np.uint8)
    csum = np.cumsum(extended, axis=0, dtype=np.uint16)
    csum = np.concatenate([np.zeros((1,) + csum.shape[1:], dtype=np.uint16), csum], axis=0)
    return csum[arc_length:] - csum[:-arc_length]


def _window_mins(values, arc_length):
    extended = np.concatenate([values, values[:arc_length - 1]], axis=0)
    mins = []
    for start in range(values.shape[0]):
        mins.append(np.min(extended[start:start + arc_length], axis=0))
    return np.stack(mins, axis=0)


def _strict_nms_3x3(score_map):
    if score_map.size == 0:
        return np.zeros_like(score_map, dtype=bool)

    padded = np.pad(score_map, 1, mode="constant", constant_values=0)
    neighbors = [
        padded[0:-2, 0:-2],
        padded[0:-2, 1:-1],
        padded[0:-2, 2:],
        padded[1:-1, 0:-2],
        padded[1:-1, 2:],
        padded[2:, 0:-2],
        padded[2:, 1:-1],
        padded[2:, 2:],
    ]
    neighbor_max = np.maximum.reduce(neighbors)
    return score_map > neighbor_max


def fast_detect_score_map_dsp(img, threshold=20, use_pretest=True):
    """
    DSP-oriented FAST score-map prototype.

    The reference implementation uses nested loops and many early-exit branches.
    This version turns the 16-point Bresenham ring into stacked image slices and
    evaluates bright/dark arc tests for the full image interior in bulk.

    The only remaining Python loops are fixed-size loops over the 16 ring samples
    and the 9-sample FAST arc. Those are intended as stand-ins for unrolled SIMD
    kernels on a DSP backend.
    """
    threshold = int(np.clip(threshold, 0, 255))
    center, ring = _stack_fast_ring(img)

    if center.size == 0:
        empty = np.empty((0, 0), dtype=np.int16)
        return empty, np.zeros((0, 0), dtype=bool)

    diff = ring - center[None, :, :]
    bright_mask = diff > threshold
    dark_mask = diff < -threshold

    if use_pretest:
        bright_seed, dark_seed = _fast_pretest(bright_mask, dark_mask)
    else:
        bright_seed = np.ones(center.shape, dtype=bool)
        dark_seed = np.ones(center.shape, dtype=bool)

    bright_window_sums = _window_sums(bright_mask, FAST_ARC_LENGTH)
    dark_window_sums = _window_sums(dark_mask, FAST_ARC_LENGTH)
    bright_valid = bright_window_sums == FAST_ARC_LENGTH
    dark_valid = dark_window_sums == FAST_ARC_LENGTH

    bright_run_mask = bright_seed & np.any(bright_valid, axis=0)
    dark_run_mask = dark_seed & np.any(dark_valid, axis=0)
    corner_mask = bright_run_mask | dark_run_mask

    bright_strength = _window_mins(diff, FAST_ARC_LENGTH)
    dark_strength = _window_mins(-diff, FAST_ARC_LENGTH)
    bright_score = np.max(np.where(bright_valid, bright_strength, 0), axis=0)
    dark_score = np.max(np.where(dark_valid, dark_strength, 0), axis=0)
    score_map = np.maximum(bright_score, dark_score).astype(np.int16)
    score_map *= corner_mask.astype(score_map.dtype)
    return score_map, corner_mask


def fast_detect_vectorized_dsp(img, threshold=20, nonmax_suppression=True, use_pretest=True):
    """
    Return cv2.KeyPoint objects using a branch-light, array-oriented FAST path.

    Key implementation ideas:
    - ring gathering is performed as 16 aligned image slices
    - contiguous 9-sample arc tests are performed via vectorized window sums
    - the FAST response is approximated as the strongest valid arc minimum
    - non-max suppression is a strict 3x3 local-maximum filter over the score map
    """
    score_map, corner_mask = fast_detect_score_map_dsp(
        img,
        threshold=threshold,
        use_pretest=use_pretest,
    )

    if score_map.size == 0:
        return []

    if nonmax_suppression:
        keep_mask = corner_mask & _strict_nms_3x3(score_map)
    else:
        keep_mask = corner_mask

    ys, xs = np.nonzero(keep_mask)
    scores = score_map[ys, xs]
    return [
        cv2.KeyPoint(
            float(x + FAST_RADIUS),
            float(y + FAST_RADIUS),
            FAST_NMS_SIZE,
            -1,
            float(score),
        )
        for y, x, score in zip(ys, xs, scores)
    ]


def compute_keypoints_dsp(
    img_pyr,
    mask_pyr,
    layer_info,
    layer_scale,
    nfeatures,
    scaleFactor,
    edgeThreshold,
    patchSize,
    scoreType,
    fastThreshold,
    harris_k,
    use_pretest=True,
):
    nlevels = len(layer_info)
    halfPatchSize = patchSize // 2

    factor = 1.0 / scaleFactor
    ndesired = nfeatures * (1 - factor) / (1 - factor ** nlevels)
    nfeatures_per_level = []
    sum_f = 0
    for _ in range(nlevels - 1):
        nf = int(round(ndesired))
        nfeatures_per_level.append(nf)
        sum_f += nf
        ndesired *= factor
    nfeatures_per_level.append(max(nfeatures - sum_f, 0))

    umax = ORB_REF.compute_umax(halfPatchSize)

    all_keypoints = []
    counters = []

    for lv in range(nlevels):
        x, y, w, h = layer_info[lv]
        img = img_pyr[y:y + h, x:x + w]
        mask = mask_pyr[y:y + h, x:x + w] if mask_pyr is not None else None

        kps = fast_detect_vectorized_dsp(
            img,
            threshold=fastThreshold,
            nonmax_suppression=True,
            use_pretest=use_pretest,
        )

        border = edgeThreshold
        kps = [
            kp for kp in kps
            if border <= kp.pt[0] < w - border and border <= kp.pt[1] < h - border
        ]

        if mask is not None and kps:
            kps = [kp for kp in kps if mask[int(round(kp.pt[1])), int(round(kp.pt[0]))] != 0]

        keep_num = 2 * nfeatures_per_level[lv] if scoreType == HARRIS_SCORE else nfeatures_per_level[lv]
        if len(kps) > keep_num:
            kps = sorted(kps, key=lambda kp: -kp.response)[:keep_num]

        for kp in kps:
            kp.octave = lv
            kp.size = patchSize * layer_scale[lv]
            kp.pt = (kp.pt[0] + x, kp.pt[1] + y)

        counters.append(len(kps))
        all_keypoints.extend(kps)

    if not all_keypoints:
        return []

    if scoreType == HARRIS_SCORE:
        ORB_REF.harris_responses(img_pyr, all_keypoints, layer_info, harris_k)
        new_all = []
        offset = 0
        for lv in range(nlevels):
            nk = counters[lv]
            kps_lv = all_keypoints[offset:offset + nk]
            kps_lv = sorted(kps_lv, key=lambda kp: -kp.response)[:nfeatures_per_level[lv]]
            new_all.extend(kps_lv)
            offset += nk
        all_keypoints = new_all

    ORB_REF.ic_angles(img_pyr, all_keypoints, layer_info, umax, halfPatchSize)

    for kp in all_keypoints:
        scale = layer_scale[kp.octave]
        lx, ly, _, _ = layer_info[kp.octave]
        kp.pt = ((kp.pt[0] - lx) * scale, (kp.pt[1] - ly) * scale)

    return all_keypoints


def orb_detect_and_compute_dsp(
    image,
    mask=None,
    nfeatures=500,
    scaleFactor=1.2,
    nlevels=8,
    edgeThreshold=31,
    firstLevel=0,
    WTA_K=2,
    scoreType=HARRIS_SCORE,
    patchSize=31,
    fastThreshold=20,
    use_pretest=True,
):
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    if mask is not None:
        mask = mask.astype(np.uint8)
        if mask.ndim == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    img_pyr, mask_pyr, layer_info, layer_scale = ORB_REF.build_pyramid(
        gray,
        nlevels,
        scaleFactor,
        firstLevel,
        edgeThreshold,
        patchSize,
        mask,
    )

    pattern = ORB_REF.init_pattern(patchSize, WTA_K)

    keypoints = compute_keypoints_dsp(
        img_pyr,
        mask_pyr,
        layer_info,
        layer_scale,
        nfeatures,
        scaleFactor,
        edgeThreshold,
        patchSize,
        scoreType,
        fastThreshold,
        HARRIS_K,
        use_pretest=use_pretest,
    )

    if len(keypoints) == 0:
        return keypoints, np.empty((0, DESCRIPTOR_SIZE), dtype=np.uint8)

    descriptors = ORB_REF.compute_descriptors(
        img_pyr,
        layer_info,
        layer_scale,
        keypoints,
        pattern,
        WTA_K,
    )
    return keypoints, descriptors


def _as_gray(img):
    if img is None:
        raise ValueError("Expected a valid image, got None")
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def _draw_keypoints(img, keypoints):
    if img.ndim == 2:
        canvas = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        canvas = img.copy()
    return cv2.drawKeypoints(
        canvas,
        keypoints,
        None,
        color=(0, 255, 0),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )


def compare_fast_detectors(img, threshold=20, save_dir="outputs"):
    gray = _as_gray(img)

    ref_start = time.perf_counter()
    ref_kps = ORB_REF.fast_detect_aligned_cv2(gray, threshold=threshold, nonmax_suppression=True)
    ref_time_ms = (time.perf_counter() - ref_start) * 1000.0

    dsp_start = time.perf_counter()
    dsp_kps = fast_detect_vectorized_dsp(gray, threshold=threshold, nonmax_suppression=True)
    dsp_time_ms = (time.perf_counter() - dsp_start) * 1000.0

    opencv_fast = cv2.FastFeatureDetector_create(
        threshold=threshold,
        nonmaxSuppression=True,
        type=cv2.FAST_FEATURE_DETECTOR_TYPE_9_16,
    )
    opencv_start = time.perf_counter()
    opencv_kps = opencv_fast.detect(gray, None)
    opencv_time_ms = (time.perf_counter() - opencv_start) * 1000.0

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    ref_vis_path = save_dir / "fast_ref_keypoints.png"
    dsp_vis_path = save_dir / "fast_dsp_keypoints.png"
    opencv_vis_path = save_dir / "fast_opencv_keypoints.png"
    cv2.imwrite(str(ref_vis_path), _draw_keypoints(img, ref_kps))
    cv2.imwrite(str(dsp_vis_path), _draw_keypoints(img, dsp_kps))
    cv2.imwrite(str(opencv_vis_path), _draw_keypoints(img, opencv_kps))

    return {
        "reference_count": len(ref_kps),
        "dsp_count": len(dsp_kps),
        "opencv_count": len(opencv_kps),
        "reference_time_ms": ref_time_ms,
        "dsp_time_ms": dsp_time_ms,
        "opencv_time_ms": opencv_time_ms,
        "reference_vis_path": str(ref_vis_path),
        "dsp_vis_path": str(dsp_vis_path),
        "opencv_vis_path": str(opencv_vis_path),
    }

if __name__ == "__main__":
    data_path = "/home/william/extdisk/data/motorEV/20260122/20260123-zbd-h265/color/76947264.0.png"
    im = cv2.imread(data_path)
    img = im.copy()
    img = cv2.resize(im, (0,0), fx=0.5, fy=0.5)
    cmp = compare_fast_detectors(img)
    print(f"reference count: {cmp['reference_count']}")
    print(f"reference time: {cmp['reference_time_ms']:.3f} ms")
    print(f"reference visualization: {cmp['reference_vis_path']}")
    print(f"dsp version count: {cmp['dsp_count']}")
    print(f"dsp version time: {cmp['dsp_time_ms']:.3f} ms")
    print(f"dsp visualization: {cmp['dsp_vis_path']}")
    print(f"opencv count: {cmp['opencv_count']}")
    print(f"opencv time: {cmp['opencv_time_ms']:.3f} ms")
    print(f"opencv visualization: {cmp['opencv_vis_path']}")
