# from nvpncc.executor.net_executor.onnxruntime.OnnxNetExecutorOnrt import OnnxNetExecutorOnrt
import cv2
import numpy as np

# ==================== Global Constants ====================
HARRIS_SCORE = 0
FAST_SCORE = 1
HARRIS_K = 0.04
DESCRIPTOR_SIZE = 32

# Official OpenCV 31x31 BRIEF sampling pattern
BIT_PATTERN_31 = np.array([
    8,-3, 9,5, 4,2, 7,-12, -11,9, -8,2, 7,-12, 12,-13,
    2,-13, 2,12, 1,-7, 1,6, -2,-10, -2,-4, -13,-13, -11,-8,
    -13,-3, -12,-9, 10,4, 11,9, -13,-8, -8,-9, -11,7, -9,12,
    7,7, 12,6, -4,-5, -3,0, -13,2, -12,-3, -9,0, -7,5,
    12,-6, 12,-1, -3,6, -2,12, -6,-13, -4,-8, 11,-13, 12,-8,
    4,7, 5,1, 5,-3, 10,-3, 3,-7, 6,12, -8,-7, -6,-2,
    -2,11, -1,-10, -13,12, -8,10, -7,3, -5,-3, -4,2, -3,7,
    -10,-12, -6,11, 5,-12, 6,-7, 5,-6, 7,-1, 1,0, 4,-5,
    9,11, 11,-13, 4,7, 4,12, 2,-1, 4,4, -4,-12, -2,7,
    -8,-5, -7,-10, 4,11, 9,12, 0,-8, 1,-13, -13,-2, -8,2,
    -3,-2, -2,3, -6,9, -4,-9, 8,12, 10,7, 0,9, 1,3,
    7,-5, 11,-10, -13,-6, -11,0, 10,7, 12,1, -6,-3, -6,12,
    10,-9, 12,-4, -13,8, -8,-12, -13,0, -8,-4, 3,3, 7,8,
    5,7, 10,-7, -1,7, 1,-12, 3,-10, 5,6, 2,-4, 3,-10,
    -13,0, -13,5, -13,-7, -12,12, -13,3, -11,8, -7,12, -4,7,
    6,-10, 12,8, -9,-1, -7,-6, -2,-5, 0,12, -12,5, -7,5,
    3,-10, 8,-13, -7,-7, -4,5, -3,-2, -1,-7, 2,9, 5,-11,
    -11,-13, -5,-13, -1,6, 0,-1, 5,-3, 5,2, -4,-13, -4,12,
    -9,-6, -9,6, -12,-10, -8,-4, 10,2, 12,-3, 7,12, 12,12,
    -7,-13, -6,5, -4,9, -3,4, 7,-1, 12,2, -7,6, -5,1,
    -13,11, -12,5, -3,7, -2,-6, 7,-8, 12,-7, -13,-7, -11,-12,
    1,-3, 12,12, 2,-6, 3,0, -4,3, -2,-13, -1,-13, 1,9,
    7,1, 8,-6, 1,-1, 3,12, 9,1, 12,6, -1,-9, -1,3,
    -13,-13, -10,5, 7,7, 10,12, 12,-5, 12,9, 6,3, 7,11,
    5,-13, 6,10, 2,-12, 2,3, 3,8, 4,-6, 2,6, 12,-13,
    9,-12, 10,3, -8,4, -7,9, -11,12, -4,-6, 1,12, 2,-8,
    6,-9, 7,-4, 2,3, 3,-2, 6,3, 11,0, 3,-3, 8,-8,
    7,8, 9,3, -11,-5, -6,-4, -10,11, -5,10, -5,-8, -3,12,
    -10,5, -9,0, 8,-1, 12,-6, 4,-6, 6,-11, -10,12, -8,7,
    4,-2, 6,7, -2,0, -2,12, -5,-8, -5,2, 7,-6, 10,12,
    -9,-13, -8,-8, -5,-13, -5,-2, 8,-8, 9,-13, -9,-11, -9,0,
    1,-8, 1,-2, 7,-4, 9,1, -2,1, -1,-4, 11,-6, 12,-11,
    -12,-9, -6,4, 3,7, 7,12, 5,5, 10,8, 0,-4, 2,8,
    -9,12, -5,-13, 0,7, 2,12, -1,2, 1,7, 5,11, 7,-9,
    3,5, 6,-8, -13,-4, -8,9, -5,9, -3,-3, -4,-7, -3,-12,
    6,5, 8,0, -7,6, -6,12, -13,6, -5,-2, 1,-10, 3,10,
    4,1, 8,-4, -2,-2, 2,-13, 2,-12, 12,12, -2,-13, 0,-6,
    4,1, 9,3, -6,-10, -3,-5, -3,-13, -1,1, 7,5, 12,-11,
    4,-2, 5,-7, -13,9, -9,-5, 7,1, 8,6, 7,-8, 7,6,
    -7,-4, -7,1, -8,11, -7,-8, -13,6, -12,-8, 2,4, 3,9,
    10,-5, 12,3, -6,-5, -6,7, 8,-3, 9,-8, 2,-12, 2,8,
    -11,-2, -10,3, -12,-13, -7,-9, -11,0, -10,-5, 5,-3, 11,8,
    -2,-13, -1,12, -1,-8, 0,9, -13,-11, -12,-5, -10,-2, -10,11,
    -3,9, -2,-13, 2,-3, 3,2, -9,-13, -4,0, -4,6, -3,-10,
    -4,12, -2,-7, -6,-11, -4,9, 6,-3, 6,11, -13,11, -5,5,
    11,11, 12,6, 7,-5, 12,-2, -1,12, 0,7, -4,-8, -3,-2,
    -7,1, -6,7, -13,-12, -8,-13, -7,-2, -6,-8, -8,5, -6,-9,
    -5,-1, -4,5, -13,7, -8,10, 1,5, 5,-13, 1,0, 10,-13,
    9,12, 10,-1, 5,-8, 10,-9, -1,11, 1,-13, -9,-3, -6,2,
    -1,-10, 1,12, -13,1, -8,-10, 8,-11, 10,-6, 2,-13, 3,-6,
    7,-13, 12,-9, -10,-10, -5,-7, -10,-8, -8,-13, 4,-6, 8,5,
    3,12, 8,-13, -4,2, -3,-3, 5,-13, 10,-12, 4,-13, 5,-1,
    -9,9, -4,3, 0,3, 3,-9, -12,1, -6,1, 3,2, 4,-8,
    -10,-10, -10,9, 8,-13, 12,12, -8,-12, -6,-5, 2,2, 3,7,
    10,6, 11,-8, 6,8, 8,-12, -7,10, -6,5, -3,-9, -3,9,
    -1,-13, -1,5, -3,-7, -3,4, -8,-2, -8,3, 4,2, 12,12,
    2,-5, 3,11, 6,-9, 11,-13, 3,-1, 7,12, 11,-1, 12,4,
    -3,0, -3,6, 4,-11, 4,12, 2,-4, 2,1, -10,-6, -8,1,
    -13,7, -11,1, -13,12, -11,-13, 6,0, 11,-13, 0,-1, 1,4,
    -13,3, -9,-2, -9,8, -6,-3, -13,-6, -8,-2, 5,-9, 8,10,
    2,7, 3,-9, -1,-6, -1,-1, 9,5, 11,-2, 11,-3, 12,-8,
    3,0, 3,5, -1,4, 0,10, 3,-6, 4,5, -13,0, -10,5,
    5,8, 12,11, 8,9, 9,-6, 7,-4, 8,-12, -10,4, -10,9,
    7,3, 12,4, 9,-7, 10,-2, 7,0, 12,-2, -1,-6, 0,-11
], dtype=np.int32).reshape(-1, 4)


# ==================== FAST Detector (keeping your fixed version) ====================
def fast_detect_aligned_cv2(img, threshold=20, nonmax_suppression=True):
    h, w = img.shape[:2]
    K = 8
    patternSize = 16
    FULL_N = patternSize + K + 1

    offsets_xy = [
        (0,  3), ( 1,  3), ( 2,  2), ( 3,  1), ( 3, 0), ( 3, -1), ( 2, -2), ( 1, -3),
        (0, -3), (-1, -3), (-2, -2), (-3, -1), (-3, 0), (-3,  1), (-2,  2), (-1,  3)
    ]
    full_offsets_xy = offsets_xy.copy()
    for i in range(patternSize, FULL_N):
        full_offsets_xy.append(offsets_xy[i - patternSize])

    keypoints = []
    threshold = min(max(threshold, 0), 255)

    threshold_tab = np.zeros(512, dtype=np.int32)
    for i in range(-255, 256):
        threshold_tab[i + 255] = 1 if i < -threshold else (2 if i > threshold else 0)

    buf = [np.zeros(w, dtype=np.int32) for _ in range(3)]
    cpbuf = [np.zeros(w + 1, dtype=np.int32) for _ in range(3)]

    for i in range(3, h - 2):
        curr = buf[(i - 3) % 3]
        curr[:] = 0
        cornerpos = cpbuf[(i - 3) % 3]
        ncorners = 0
        cornerpos_base = 1

        if i < h - 3:
            j = 3
            while j < w - 3:
                v = int(img[i, j])
                tab_base = 255 - v

                def get_pixel_int(off_idx):
                    dx, dy = offsets_xy[off_idx]
                    return int(img[i + dy, j + dx])

                d = threshold_tab[tab_base + get_pixel_int(0)] | threshold_tab[tab_base + get_pixel_int(8)]
                if d == 0:
                    j += 1
                    continue

                d &= threshold_tab[tab_base + get_pixel_int(2)] | threshold_tab[tab_base + get_pixel_int(10)]
                d &= threshold_tab[tab_base + get_pixel_int(4)] | threshold_tab[tab_base + get_pixel_int(12)]
                d &= threshold_tab[tab_base + get_pixel_int(6)] | threshold_tab[tab_base + get_pixel_int(14)]
                if d == 0:
                    j += 1
                    continue

                d &= threshold_tab[tab_base + get_pixel_int(1)] | threshold_tab[tab_base + get_pixel_int(9)]
                d &= threshold_tab[tab_base + get_pixel_int(3)] | threshold_tab[tab_base + get_pixel_int(11)]
                d &= threshold_tab[tab_base + get_pixel_int(5)] | threshold_tab[tab_base + get_pixel_int(13)]
                d &= threshold_tab[tab_base + get_pixel_int(7)] | threshold_tab[tab_base + get_pixel_int(15)]
                if d == 0:
                    j += 1
                    continue

                if d & 1:
                    vt = v - threshold
                    count = 0
                    for k in range(FULL_N):
                        dx, dy = full_offsets_xy[k]
                        x_val = int(img[i + dy, j + dx])
                        if x_val < vt:
                            count += 1
                            if count > K:
                                cornerpos[cornerpos_base + ncorners] = j
                                ncorners += 1
                                if nonmax_suppression:
                                    d_vals = [v - int(img[i + dy, j + dx]) for dx, dy in full_offsets_xy]
                                    a0 = threshold
                                    for k_loop in range(0, 16, 2):
                                        a = min(d_vals[k_loop+1], d_vals[k_loop+2])
                                        a = min(a, d_vals[k_loop+3])
                                        if a <= a0: continue
                                        a = min(a, d_vals[k_loop+4])
                                        a = min(a, d_vals[k_loop+5])
                                        a = min(a, d_vals[k_loop+6])
                                        a = min(a, d_vals[k_loop+7])
                                        a = min(a, d_vals[k_loop+8])
                                        a0 = max(a0, min(a, d_vals[k_loop]))
                                        a0 = max(a0, min(a, d_vals[k_loop+9]))
                                    b0 = -a0
                                    for k_loop in range(0, 16, 2):
                                        b = max(d_vals[k_loop+1], d_vals[k_loop+2])
                                        b = max(b, d_vals[k_loop+3])
                                        b = max(b, d_vals[k_loop+4])
                                        b = max(b, d_vals[k_loop+5])
                                        if b >= b0: continue
                                        b = max(b, d_vals[k_loop+6])
                                        b = max(b, d_vals[k_loop+7])
                                        b = max(b, d_vals[k_loop+8])
                                        b0 = min(b0, max(b, d_vals[k_loop]))
                                        b0 = min(b0, max(b, d_vals[k_loop+9]))
                                    curr[j] = -b0 - 1
                                break
                        else:
                            count = 0

                if d & 2:
                    vt = v + threshold
                    count = 0
                    for k in range(FULL_N):
                        dx, dy = full_offsets_xy[k]
                        x_val = int(img[i + dy, j + dx])
                        if x_val > vt:
                            count += 1
                            if count > K:
                                cornerpos[cornerpos_base + ncorners] = j
                                ncorners += 1
                                if nonmax_suppression:
                                    d_vals = [v - int(img[i + dy, j + dx]) for dx, dy in full_offsets_xy]
                                    a0 = threshold
                                    for k_loop in range(0, 16, 2):
                                        a = min(d_vals[k_loop+1], d_vals[k_loop+2])
                                        a = min(a, d_vals[k_loop+3])
                                        if a <= a0: continue
                                        a = min(a, d_vals[k_loop+4])
                                        a = min(a, d_vals[k_loop+5])
                                        a = min(a, d_vals[k_loop+6])
                                        a = min(a, d_vals[k_loop+7])
                                        a = min(a, d_vals[k_loop+8])
                                        a0 = max(a0, min(a, d_vals[k_loop]))
                                        a0 = max(a0, min(a, d_vals[k_loop+9]))
                                    b0 = -a0
                                    for k_loop in range(0, 16, 2):
                                        b = max(d_vals[k_loop+1], d_vals[k_loop+2])
                                        b = max(b, d_vals[k_loop+3])
                                        b = max(b, d_vals[k_loop+4])
                                        b = max(b, d_vals[k_loop+5])
                                        if b >= b0: continue
                                        b = max(b, d_vals[k_loop+6])
                                        b = max(b, d_vals[k_loop+7])
                                        b = max(b, d_vals[k_loop+8])
                                        b0 = min(b0, max(b, d_vals[k_loop]))
                                        b0 = min(b0, max(b, d_vals[k_loop+9]))
                                    curr[j] = -b0 - 1
                                break
                        else:
                            count = 0

                j += 1

        cornerpos[0] = ncorners

        if i == 3:
            continue

        prev = buf[(i - 4 + 3) % 3]
        pprev = buf[(i - 5 + 3) % 3]
        cornerpos_prev = cpbuf[(i - 4 + 3) % 3]
        ncorners_prev = cornerpos_prev[0]

        for k in range(ncorners_prev):
            j = cornerpos_prev[1 + k]
            score = prev[j]
            if not nonmax_suppression or \
               (score > prev[j+1] and score > prev[j-1] and
                score > pprev[j-1] and score > pprev[j] and score > pprev[j+1] and
                score > curr[j-1] and score > curr[j] and score > curr[j+1]):
                keypoints.append(cv2.KeyPoint(float(j), float(i-1), 7.0, -1, float(score)))

    return keypoints


# ==================== Pyramid Construction (aligned with OpenCV source) ====================
def build_pyramid(image, nlevels, scaleFactor, firstLevel, edgeThreshold, patchSize, mask=None):
    border = edgeThreshold + patchSize
    layer_info = []   # Position of each level in the full pyramid image (x, y, w, h)
    layer_scale = []

    level0_inv_scale = 1.0 / (scaleFactor ** (0 - firstLevel))
    level0_h = int(round(image.shape[0] * level0_inv_scale))
    level0_w = int(round(image.shape[1] * level0_inv_scale))

    x_ofs, y_ofs = 0, 0
    row_h = 0
    buf_w = 0
    for lv in range(nlevels):
        scale = scaleFactor ** (lv - firstLevel)
        layer_scale.append(scale)
        h = int(round(image.shape[0] / scale))
        w = int(round(image.shape[1] / scale))
        whole_h = h + 2 * border
        whole_w = w + 2 * border
        if x_ofs + whole_w > buf_w:
            x_ofs = 0
            y_ofs += row_h
            row_h = 0
        layer_info.append((x_ofs + border, y_ofs + border, w, h))
        x_ofs += whole_w
        row_h = max(row_h, whole_h)
        buf_w = max(buf_w, x_ofs)

    buf_h = y_ofs + row_h
    pyr = np.zeros((buf_h, buf_w), dtype=np.uint8)
    mask_pyr = np.zeros((buf_h, buf_w), dtype=np.uint8) if mask is not None else None

    prev_img = image
    prev_mask = mask

    for lv in range(nlevels):
        x, y, w, h = layer_info[lv]
        scale = layer_scale[lv]

        if lv != firstLevel:
            cur_h = int(round(image.shape[0] / scale))
            cur_w = int(round(image.shape[1] / scale))
            cur_img = cv2.resize(prev_img, (cur_w, cur_h), interpolation=cv2.INTER_LINEAR)
            if mask is not None:
                cur_mask = cv2.resize(prev_mask, (cur_w, cur_h), interpolation=cv2.INTER_LINEAR)
                if lv > firstLevel:
                    _, cur_mask = cv2.threshold(cur_mask, 254, 0, cv2.THRESH_TOZERO)
        else:
            cur_img = prev_img
            cur_mask = prev_mask

        cur_img_border = cv2.copyMakeBorder(cur_img, border, border, border, border, cv2.BORDER_REFLECT_101)
        pyr[y-border:y-border+cur_img_border.shape[0], x-border:x-border+cur_img_border.shape[1]] = cur_img_border

        if mask is not None:
            cur_mask_border = cv2.copyMakeBorder(cur_mask, border, border, border, border, cv2.BORDER_CONSTANT, value=0)
            mask_pyr[y-border:y-border+cur_mask_border.shape[0], x-border:x-border+cur_mask_border.shape[1]] = cur_mask_border

        prev_img = cur_img
        prev_mask = cur_mask if mask is not None else None

    return pyr, mask_pyr, layer_info, layer_scale


# ==================== Helper Functions ====================
def init_pattern(patchSize, WTA_K):
    if patchSize == 31:
        return BIT_PATTERN_31.copy()
    rng = np.random.RandomState(0x34985739)
    npoints = 512
    pattern = rng.randint(-patchSize//2, patchSize//2+1, size=(npoints, 2))
    if WTA_K == 2:
        return pattern.astype(np.int32).reshape(-1, 4)
    tupleSize = WTA_K
    ntuples = DESCRIPTOR_SIZE * 8 // tupleSize
    indices = rng.choice(len(pattern), size=(ntuples, tupleSize), replace=True)
    return pattern[indices].reshape(-1, 2 * tupleSize).astype(np.int32)


def compute_umax(halfPatchSize):
    umax = []
    vmax = int(np.floor(halfPatchSize * np.sqrt(2.0) / 2 + 1))
    vmin = int(np.ceil(halfPatchSize * np.sqrt(2.0) / 2))
    for v in range(vmax + 1):
        umax.append(int(round(np.sqrt(halfPatchSize ** 2 - v ** 2))))
    for v in range(halfPatchSize, vmin - 1, -1):
        v0 = 0
        while umax[v0] == umax[v0 + 1]:
            v0 += 1
        umax.append(v0)
    return np.array(umax[:halfPatchSize + 1], dtype=np.int32)


def harris_responses(img_pyr, keypoints, layer_info, HARRIS_K):
    """
    Use the standard OpenCV Harris computation pipeline:
    Sobel (ksize=3) + boxFilter (sum) + Harris response formula
    """
    blockSize = 7
    ksize = 3
    # Compute the scale factor (aligned with OpenCV)
    scale = 1.0 / ((1 << (ksize - 1)) * blockSize * 255.0)

    for kp in keypoints:
        lv = kp.octave
        lx, ly, w, h = layer_info[lv]

        # Extract the ROI for the current pyramid level
        roi = img_pyr[ly:ly+h, lx:lx+w].astype(np.float32)

        # Compute gradients (with scale)
        Dx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=ksize, scale=scale, borderType=cv2.BORDER_REFLECT_101)
        Dy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=ksize, scale=scale, borderType=cv2.BORDER_REFLECT_101)

        # Covariance terms
        a = Dx * Dx
        b = Dx * Dy
        c = Dy * Dy

        # Sum with box filtering (normalize=False means summation)
        a_sum = cv2.boxFilter(a, -1, (blockSize, blockSize), normalize=False, borderType=cv2.BORDER_REFLECT_101)
        b_sum = cv2.boxFilter(b, -1, (blockSize, blockSize), normalize=False, borderType=cv2.BORDER_REFLECT_101)
        c_sum = cv2.boxFilter(c, -1, (blockSize, blockSize), normalize=False, borderType=cv2.BORDER_REFLECT_101)

        # Compute the response map
        det = a_sum * c_sum - b_sum * b_sum
        trace = a_sum + c_sum
        response_map = det - HARRIS_K * trace * trace

        # Read the response at the keypoint position from the response map
        x_kp = int(round(kp.pt[0] - lx))
        y_kp = int(round(kp.pt[1] - ly))
        if 0 <= x_kp < w and 0 <= y_kp < h:
            kp.response = response_map[y_kp, x_kp]
        else:
            kp.response = 0.0


def ic_angles(img_pyr, keypoints, layer_info, umax, half_k):
    for kp in keypoints:
        x0 = int(round(kp.pt[0]))
        y0 = int(round(kp.pt[1]))
        lv = kp.octave
        lx, ly, _, _ = layer_info[lv]

        m_01 = 0
        m_10 = 0

        for u in range(-half_k, half_k + 1):
            m_10 += u * int(img_pyr[y0, x0 + u])

        for v in range(1, half_k + 1):
            d = umax[v]
            row_plus = img_pyr[y0 + v, x0 - d:x0 + d + 1].astype(np.int32)
            row_minus = img_pyr[y0 - v, x0 - d:x0 + d + 1].astype(np.int32)
            m_01 += v * np.sum(row_plus - row_minus)
            u_vals = np.arange(-d, d + 1)
            m_10 += np.sum(u_vals * (row_plus + row_minus))

        kp.angle = np.rad2deg(np.arctan2(m_01, m_10)) % 360.0


# ==================== Added: Bilinear Interpolation and cvRound Emulation ====================
def cv_round(x):
    """Emulate OpenCV's cvRound (round half away from zero)."""
    return int(x + 0.5) if x >= 0 else int(x - 0.5)


def bilinear_interpolate(img, x, y):
    """Bilinear interpolation with edge-pixel border extension."""
    h, w = img.shape[:2]
    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    x1 = x0 + 1
    y1 = y0 + 1

    # Clamp coordinates to the valid image range
    x0 = max(0, min(x0, w - 1))
    x1 = max(0, min(x1, w - 1))
    y0 = max(0, min(y0, h - 1))
    y1 = max(0, min(y1, h - 1))

    dx = x - x0
    dy = y - y0

    Ia = float(img[y0, x0])
    Ib = float(img[y1, x0])
    Ic = float(img[y0, x1])
    Id = float(img[y1, x1])

    wa = (1 - dx) * (1 - dy)
    wb = (1 - dx) * dy
    wc = dx * (1 - dy)
    wd = dx * dy

    return wa * Ia + wb * Ib + wc * Ic + wd * Id


# ==================== Descriptor Computation (fixed: bilinear interpolation + scale correction) ====================
def compute_descriptors(img_pyr, layer_info, layer_scale, keypoints, pattern, WTA_K):
    dsize = DESCRIPTOR_SIZE
    nkp = len(keypoints)
    if nkp == 0:
        return np.empty((0, dsize), dtype=np.uint8)

    # Apply Gaussian blur to each pyramid level image (consistent with OpenCV)
    for lv in range(len(layer_info)):
        x, y, w, h = layer_info[lv]
        roi = img_pyr[y:y+h, x:x+w]
        blurred = cv2.GaussianBlur(roi, (7, 7), 2, borderType=cv2.BORDER_REFLECT_101)
        img_pyr[y:y+h, x:x+w] = blurred

    desc = np.zeros((nkp, dsize), dtype=np.uint8)

    for i, kp in enumerate(keypoints):
        lv = kp.octave
        lx, ly, _, _ = layer_info[lv]
        scale = 1.0 / layer_scale[lv]          # Map keypoint coordinates back to pyramid-level coordinates
        angle = np.deg2rad(kp.angle)
        ca, sa = np.cos(angle), np.sin(angle)

        # Precise floating-point keypoint position in the current pyramid level image
        cx = kp.pt[0] * scale + lx
        cy = kp.pt[1] * scale + ly

        if WTA_K == 2:
            for j in range(dsize):
                val = 0
                for bit in range(8):
                    idx = j * 8 + bit
                    p1 = pattern[idx, 0:2]
                    p2 = pattern[idx, 2:4]

                    # Rotate the sample points and multiply by the scale factor
                    # because the pattern is defined at the original image scale
                    x1 = (p1[0] * ca - p1[1] * sa) * scale
                    y1 = (p1[0] * sa + p1[1] * ca) * scale
                    x2 = (p2[0] * ca - p2[1] * sa) * scale
                    y2 = (p2[0] * sa + p2[1] * ca) * scale

                    px1 = cx + x1
                    py1 = cy + y1
                    px2 = cx + x2
                    py2 = cy + y2

                    # Use bilinear interpolation to obtain grayscale values
                    v1 = bilinear_interpolate(img_pyr, px1, py1)
                    v2 = bilinear_interpolate(img_pyr, px2, py2)

                    if v1 < v2:
                        val |= (1 << bit)
                desc[i, j] = val
    return desc


# ==================== Main Keypoint Detection Pipeline ====================
def compute_keypoints(img_pyr, mask_pyr, layer_info, layer_scale,
                      nfeatures, scaleFactor, edgeThreshold, patchSize,
                      scoreType, fastThreshold, HARRIS_K):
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

    umax = compute_umax(halfPatchSize)

    all_keypoints = []
    counters = []

    for lv in range(nlevels):
        x, y, w, h = layer_info[lv]
        img = img_pyr[y:y+h, x:x+w]
        mask = mask_pyr[y:y+h, x:x+w] if mask_pyr is not None else None

        kps = fast_detect_aligned_cv2(img, threshold=fastThreshold, nonmax_suppression=True)

        border = edgeThreshold
        kps = [kp for kp in kps
               if border <= kp.pt[0] < w - border and border <= kp.pt[1] < h - border]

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
        harris_responses(img_pyr, all_keypoints, layer_info, HARRIS_K)
        new_all = []
        offset = 0
        for lv in range(nlevels):
            nk = counters[lv]
            kps_lv = all_keypoints[offset:offset+nk]
            kps_lv = sorted(kps_lv, key=lambda kp: -kp.response)[:nfeatures_per_level[lv]]
            new_all.extend(kps_lv)
            offset += nk
        all_keypoints = new_all

    ic_angles(img_pyr, all_keypoints, layer_info, umax, halfPatchSize)

    for kp in all_keypoints:
        scale = layer_scale[kp.octave]
        lx, ly, _, _ = layer_info[kp.octave]
        kp.pt = ((kp.pt[0] - lx) * scale, (kp.pt[1] - ly) * scale)

    return all_keypoints


# ==================== Main Entry ====================
def orb_detect_and_compute(image, mask=None, nfeatures=500, scaleFactor=1.2, nlevels=8,
                           edgeThreshold=31, firstLevel=0, WTA_K=2,
                           scoreType=HARRIS_SCORE, patchSize=31, fastThreshold=20):
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    if mask is not None:
        mask = mask.astype(np.uint8)
        if mask.ndim == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    img_pyr, mask_pyr, layer_info, layer_scale = build_pyramid(
        gray, nlevels, scaleFactor, firstLevel, edgeThreshold, patchSize, mask
    )

    pattern = init_pattern(patchSize, WTA_K)

    keypoints = compute_keypoints(
        img_pyr, mask_pyr, layer_info, layer_scale,
        nfeatures, scaleFactor, edgeThreshold, patchSize,
        scoreType, fastThreshold, HARRIS_K
    )

    if len(keypoints) == 0:
        return keypoints, np.empty((0, DESCRIPTOR_SIZE), dtype=np.uint8)

    descriptors = compute_descriptors(img_pyr, layer_info, layer_scale, keypoints, pattern, WTA_K)
    return keypoints, descriptors


# ==================== Comparison Test (display two orientation-marked images independently) ====================
def compare_orb(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    params = dict(
        nfeatures=500,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=31,
        firstLevel=0,
        WTA_K=2,
        scoreType=HARRIS_SCORE,
        patchSize=31,
        fastThreshold=20
    )

    # Custom ORB
    kp_my, desc_my = orb_detect_and_compute(gray, **params)
    print("-------------------------------------------------------")
    print(f"desc_my shape: {desc_my.shape}")
    print(f"desc_my dtype: {desc_my.dtype}")
    print("-------------------------------------------------------")

    return desc_my

class ORBInitParam():

    customOpNameType = 'ORB'
    customImplFuncName = 'ORB'
    ImplTypes = 'cpu'
    modelOp_attrs = {
    }

    modelOp_weights = {
    }

    # Custom operator input and output data type
    NodeInputTypeDict = ['uint8']
    NodeOutputTypeDict = ['uint8']

    def Infer(param, *inTensorShapes) :
        outshape0 = [1, 1, 500, 32]
        return [outshape0]

    def GetAuxSpaceSize(pudiNode) :
        return 0

    def Executor(inFeatureMaps, inParams, inputTypeList, outputTypeList):
        inFeatureMapsList = []
        for i in list(inFeatureMaps.keys()):
            inFeatureMapsList.append(inFeatureMaps[i])
        src0 = inFeatureMapsList[0]
        src0 = np.squeeze(src0)

        if len(src0.shape) == 3 and src0.shape[0] in [1, 3]:
            src0 = np.transpose(src0, (1, 2, 0))
        src0 = cv2.cvtColor(src0, cv2.COLOR_RGB2BGR)
        
        # 2. Run ORB inference
        dst0 = compare_orb(src0)

        # 3. Force padding to a fixed 500 descriptors
        # to handle empty arrays or insufficient descriptor counts
        fixed_num = 500
        desc_size = 32
        # fixed_desc = np.zeros((fixed_num, desc_size), dtype=np.uint8)
        # copy_num = min(dst0.shape[0], fixed_num)
        # if copy_num > 0:
        #     fixed_desc[:copy_num] = dst0[:copy_num]

        # 4. Reshape to the 4D format required by the framework [1,1,500,32]
        dst0 = dst0.reshape(1, 1, fixed_num, desc_size)

        return dst0
