"""Fixed edge extraction and tangent strokes inspired by Xu et al., Sec. 4.2."""
import cv2
import numpy as np


def edge_map(rgb, low=60, high=120):
    gray = cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(np.rint(gray * 255).astype(np.uint8), low, high,
                      apertureSize=3, L2gradient=True) > 0
    return gray, edges


def pencil_sketch(rgb, low=60, high=120, seed=2831):
    """Return binary edges and a grayscale sketch; settings are shared across methods."""
    gray, edges = edge_map(rgb, low, high)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    magnitude = np.hypot(gx, gy)
    theta = np.arctan2(gy, gx) + np.pi / 2
    h, w = gray.shape
    rng = np.random.default_rng(seed)
    # Identical per-pixel random fields control rendering variation across methods.
    sample = rng.random((h, w)) < 0.55
    dx = rng.normal(0, 0.5, (h, w))
    dy = rng.normal(0, 0.5, (h, w))
    angle = rng.normal(0, 0.12, (h, w))
    canvas = np.full((h, w), 255, np.uint8)
    for y, x in zip(*np.nonzero(edges & sample)):
        t = theta[y, x] + angle[y, x]
        cx, cy = x + dx[y, x], y + dy[y, x]
        ux, uy = 2.5 * np.cos(t), 2.5 * np.sin(t)
        p1 = (round(cx - ux), round(cy - uy))
        p2 = (round(cx + ux), round(cy + uy))
        left, right = max(0, min(p1[0], p2[0]) - 2), min(w, max(p1[0], p2[0]) + 3)
        top, bottom = max(0, min(p1[1], p2[1]) - 2), min(h, max(p1[1], p2[1]) + 3)
        if left >= right or top >= bottom:
            continue
        patch = np.full((bottom - top, right - left), 255, np.uint8)
        shade = int(round(255 * (1 - np.clip(magnitude[y, x] / 0.25, 0, 1))))
        cv2.line(patch, (p1[0] - left, p1[1] - top),
                 (p2[0] - left, p2[1] - top), shade, 1, cv2.LINE_AA)
        canvas[top:bottom, left:right] = np.minimum(canvas[top:bottom, left:right], patch)
    return edges, canvas
