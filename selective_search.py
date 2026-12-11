"""Selective Search (Uijlings et al., IJCV 2013) - cai dat lai bang numpy + scikit-image.

Can thiet vi R-CNN / Fast R-CNN KHONG tu sinh vung de xuat: ca hai nhan proposal
tu mot thuat toan ngoai, khong hoc. (Faster R-CNN moi thay buoc nay bang RPN.)

Quy trinh:
  1. Phan vung ban dau bang Felzenszwalb-Huttenlocher (graph-based).
  2. Dac trung moi vung: histogram mau 25 bin/kenh, histogram texture
     (dao ham Gauss 8 huong x 10 bin/kenh), dien tich, bbox.
  3. Gop tham lam cap vung lan can giong nhau nhat:
       s = a1*s_mau + a2*s_texture + a3*s_size + a4*s_fill
     Moi vung sinh ra trong qua trinh gop la mot proposal.
  4. Da chien luoc: nhieu khong gian mau x nhieu k x nhieu to hop do do,
     roi hop va khu trung (dung "fast mode" cua bai bao).
"""
import heapq

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.color import rgb2hsv, rgb2lab
from skimage.segmentation import felzenszwalb

N_COLOR_BINS = 25
N_TEXT_BINS = 10
N_ORIENT = 8


def _to_space(img, space):
    """img: float32 HxWx3 trong [0,1] (RGB) -> khong gian mau dich, moi kenh ve [0,1]."""
    if space == "rgb":
        return img
    if space == "hsv":
        return rgb2hsv(img).astype(np.float32)
    if space == "lab":
        lab = rgb2lab(img).astype(np.float32)
        lab[..., 0] /= 100.0
        lab[..., 1:] = (lab[..., 1:] + 128.0) / 255.0
        return lab
    if space == "rgi":   # r, g, intensity  (bai bao: bat bien voi bong/sang)
        s = img.sum(2, keepdims=True) + 1e-6
        out = np.concatenate([img[..., :2] / s, img.mean(2, keepdims=True)], 2)
        return out.astype(np.float32)
    raise ValueError(space)


def _bin_image(img, nbins):
    return np.clip((img * nbins).astype(np.int32), 0, nbins - 1)


def _region_hist(labels, nseg, binned, nbins):
    """Histogram L1-chuan hoa cho tung vung, gop ca C kenh thanh 1 vector."""
    c = binned.shape[2]
    out = np.empty((nseg, c * nbins), np.float32)
    flat = labels.ravel()
    for k in range(c):
        idx = flat * nbins + binned[..., k].ravel()
        h = np.bincount(idx, minlength=nseg * nbins).reshape(nseg, nbins)
        out[:, k * nbins:(k + 1) * nbins] = h
    out /= np.maximum(out.sum(1, keepdims=True), 1.0)
    return out


def _texture_binned(img, nbins):
    """Dao ham Gauss sigma=1 theo 8 huong cho moi kenh -> anh nhan bin (H,W,3*8)."""
    gx = np.stack([gaussian_filter(img[..., k], 1.0, order=(0, 1))
                   for k in range(img.shape[2])], -1)
    gy = np.stack([gaussian_filter(img[..., k], 1.0, order=(1, 0))
                   for k in range(img.shape[2])], -1)
    outs = []
    for t in range(N_ORIENT):
        a = np.pi * t / N_ORIENT
        d = np.cos(a) * gx + np.sin(a) * gy
        # chuan hoa robust ve [0,1] roi chia bin
        s = np.abs(d).max() + 1e-6
        outs.append(np.clip((d / (2 * s) + 0.5), 0, 1 - 1e-6))
    stack = np.concatenate(outs, -1)
    return (stack * nbins).astype(np.int32)


def _neighbours(labels, nseg):
    """Cap vung ke nhau (4-lien thong)."""
    pairs = set()
    for a, b in ((labels[:, :-1], labels[:, 1:]), (labels[:-1], labels[1:])):
        d = a != b
        u = np.minimum(a[d], b[d]); v = np.maximum(a[d], b[d])
        pairs.update(zip(u.tolist(), v.tolist()))
    return pairs


def _single_pass(img_rgb, space, scale, sim_flags, min_size=20):
    """Mot chien luoc: tra ve list bbox (x1,y1,x2,y2) o do phan giai cua img_rgb."""
    H, W = img_rgb.shape[:2]
    im_size = float(H * W)
    cimg = _to_space(img_rgb, space)

    labels = felzenszwalb(cimg, scale=scale, sigma=0.8, min_size=min_size, channel_axis=-1)
    nseg = int(labels.max()) + 1
    if nseg < 2:
        return []

    use_c, use_t, use_s, use_f = sim_flags
    hist_c = _region_hist(labels, nseg, _bin_image(cimg, N_COLOR_BINS), N_COLOR_BINS) \
        if use_c else None
    hist_t = _region_hist(labels, nseg, _texture_binned(cimg, N_TEXT_BINS), N_TEXT_BINS) \
        if use_t else None

    size = np.bincount(labels.ravel(), minlength=nseg).astype(np.float64)
    yy, xx = np.indices((H, W))
    ys = yy.ravel().astype(np.float64); xs = xx.ravel().astype(np.float64)
    flat = labels.ravel()
    x1 = np.full(nseg, W, np.float64); y1 = np.full(nseg, H, np.float64)
    x2 = np.zeros(nseg); y2 = np.zeros(nseg)
    np.minimum.at(x1, flat, xs); np.minimum.at(y1, flat, ys)
    np.maximum.at(x2, flat, xs); np.maximum.at(y2, flat, ys)

    # trang thai cac vung dang hoat dong; vung gop moi duoc cap id moi
    cap = 2 * nseg + 2
    def grow(arr, fill=0.0):
        new = np.full((cap,) + arr.shape[1:], fill, arr.dtype)
        new[:len(arr)] = arr
        return new
    size = grow(size); x1 = grow(x1, W); y1 = grow(y1, H); x2 = grow(x2); y2 = grow(y2)
    if hist_c is not None: hist_c = grow(hist_c)
    if hist_t is not None: hist_t = grow(hist_t)
    alive = np.zeros(cap, bool); alive[:nseg] = True

    neigh = {i: set() for i in range(nseg)}
    for u, v in _neighbours(labels, nseg):
        neigh[u].add(v); neigh[v].add(u)

    def sim(i, j):
        s = 0.0
        if use_c: s += np.minimum(hist_c[i], hist_c[j]).sum()
        if use_t: s += np.minimum(hist_t[i], hist_t[j]).sum()
        if use_s: s += 1.0 - (size[i] + size[j]) / im_size
        if use_f:
            bb = (max(x2[i], x2[j]) - min(x1[i], x1[j]) + 1) * \
                 (max(y2[i], y2[j]) - min(y1[i], y1[j]) + 1)
            s += 1.0 - (bb - size[i] - size[j]) / im_size
        return s

    heap = []
    for i in range(nseg):
        for j in neigh[i]:
            if i < j:
                heapq.heappush(heap, (-sim(i, j), i, j))

    boxes = [(x1[i], y1[i], x2[i], y2[i]) for i in range(nseg)]
    nxt = nseg
    while heap:
        negs, i, j = heapq.heappop(heap)
        if not (alive[i] and alive[j]) or j not in neigh[i]:
            continue                      # cap da cu (xoa lazy)
        k = nxt; nxt += 1
        if k >= cap:
            break
        si, sj = size[i], size[j]
        size[k] = si + sj
        x1[k] = min(x1[i], x1[j]); y1[k] = min(y1[i], y1[j])
        x2[k] = max(x2[i], x2[j]); y2[k] = max(y2[i], y2[j])
        if use_c: hist_c[k] = (si * hist_c[i] + sj * hist_c[j]) / (si + sj)
        if use_t: hist_t[k] = (si * hist_t[i] + sj * hist_t[j]) / (si + sj)
        alive[i] = alive[j] = False; alive[k] = True
        nb = (neigh.pop(i) | neigh.pop(j)) - {i, j}
        neigh[k] = set()
        for n in nb:
            if not alive[n]:
                continue
            neigh[n].discard(i); neigh[n].discard(j); neigh[n].add(k)
            neigh[k].add(n)
            heapq.heappush(heap, (-sim(k, n), min(k, n), max(k, n)))
        boxes.append((x1[k], y1[k], x2[k], y2[k]))
    return boxes


# "fast mode" cua bai bao: 2 khong gian mau x 2 to hop do do x 2 gia tri k
FAST = [(sp, k, fl)
        for sp in ("hsv", "lab")
        for k in (50, 100)
        for fl in ((True, True, True, True), (False, True, True, True))]
QUALITY = [(sp, k, fl)
           for sp in ("hsv", "lab", "rgb", "rgi")
           for k in (50, 100, 150, 300)
           for fl in ((True, True, True, True), (False, True, True, True),
                      (True, True, False, True), (False, False, False, True))]
SINGLE = [("hsv", 100, (True, True, True, True))]
STRATEGIES = {"fast": FAST, "quality": QUALITY, "single": SINGLE}


def selective_search(img_rgb_uint8, mode="fast", short_side=360,
                     min_box=16, max_boxes=2000, seed=0):
    """Tra ve (N,4) int32 bbox (x1,y1,x2,y2) o toa do anh GOC.

    short_side: thu nho anh truoc khi phan vung cho nhanh (box duoc scale tra lai).
    """
    H0, W0 = img_rgb_uint8.shape[:2]
    scale_f = 1.0
    img = img_rgb_uint8
    if short_side and min(H0, W0) > short_side:
        scale_f = short_side / min(H0, W0)
        import cv2
        img = cv2.resize(img, (int(round(W0 * scale_f)), int(round(H0 * scale_f))),
                         interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0

    allb = []
    for space, k, flags in STRATEGIES[mode]:
        try:
            allb += _single_pass(img, space, k, flags)
        except Exception:
            continue
    if not allb:
        return np.zeros((0, 4), np.int32)

    b = np.asarray(allb, np.float64) / scale_f
    b[:, 2] += 1.0 / scale_f - 1.0          # x2,y2 la toa do pixel cuoi -> bao phu
    b[:, 3] += 1.0 / scale_f - 1.0
    b = np.round(b)
    b[:, 0] = np.clip(b[:, 0], 0, W0 - 1); b[:, 1] = np.clip(b[:, 1], 0, H0 - 1)
    b[:, 2] = np.clip(b[:, 2], 0, W0 - 1); b[:, 3] = np.clip(b[:, 3], 0, H0 - 1)

    w = b[:, 2] - b[:, 0]; h = b[:, 3] - b[:, 1]
    keep = (w >= min_box) & (h >= min_box)
    b = b[keep]
    b = np.unique(b.astype(np.int32), axis=0)

    if max_boxes and len(b) > max_boxes:
        # bai bao: xep hang ngau nhien de khong thien vi vung lon
        rng = np.random.default_rng(seed)
        b = b[rng.permutation(len(b))[:max_boxes]]
    return b
