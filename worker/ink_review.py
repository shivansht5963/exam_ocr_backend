"""Local triage only. Flag geometry for a teacher without editing handwriting."""
import cv2
import numpy as np
from PIL import Image, ImageOps


def review_ink(path):
    with Image.open(path) as src:
        im = ImageOps.exif_transpose(src).convert("L")
        im.thumbnail((1000, 1300))
        ink = (np.asarray(im) < 145).astype("uint8")
    height, width = ink.shape
    if width < 100 or height < 30:
        return []
    _, _, components, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    flags = []
    # Sparse outlines substantially taller and wider than a typical word.
    for _, _, w, h, area in components[1:]:
        if min(w, h) > width * .10 and max(w, h) < width * .80 and .016 < area/(w*h) < .24:
            return ["diagram=possible drawing, verify original"]
    # A continuous stroke through ink on both sides, not just a baseline.
    lines = cv2.HoughLinesP(ink * 255, 1, np.pi / 180, max(16, width//44),
                            minLineLength=width*.055, maxLineGap=2)
    if lines is not None:
        gap = max(2, width//300)
        for x, y, u, v in lines[:, 0, :][:120]:
            if not width*.055 < u-x < width*.75 or abs(v-y) > .55*(u-x):
                continue
            xs = np.arange(x, u+1)
            ys = np.rint(y+(v-y)*(xs-x)/(u-x)).astype(int)
            if min(y, v, height-y, height-v) < gap*5 or ink[ys, xs].mean() < .70:
                continue
            offsets = np.arange(gap+1, gap*4+1)[:, None]
            above = ink[np.maximum(0, ys-offsets), xs].any(axis=0)
            below = ink[np.minimum(height-1, ys+offsets), xs].any(axis=0)
            if min(above.mean(), below.mean()) > .08 and (above & below).sum() >= 3:
                flags.append("possible strike-through, verify original")
                break
    return flags
