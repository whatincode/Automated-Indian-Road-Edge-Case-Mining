import cv2
import numpy as np


def paste_sprite(frame, sprite_bgra, x_feet, y_feet, height_px):
    """Blend a BGRA sprite onto a BGR frame.
    The sprite's bottom-centre (the feet) lands on (x_feet, y_feet)."""
    height_px = int(round(height_px))
    if height_px < 2:
        return frame
    scale = height_px / sprite_bgra.shape[0]
    width_px = max(1, int(round(sprite_bgra.shape[1] * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    sp = cv2.resize(sprite_bgra, (width_px, height_px), interpolation=interp)

    x0 = int(round(x_feet - width_px / 2))
    y0 = int(round(y_feet - height_px))
    H, W = frame.shape[:2]

    # only the part of the sprite that is inside the frame
    fx0, fy0 = max(x0, 0), max(y0, 0)
    fx1, fy1 = min(x0 + width_px, W), min(y0 + height_px, H)
    if fx0 >= fx1 or fy0 >= fy1:
        return frame
    sp = sp[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0]

    alpha = sp[..., 3:4].astype(np.float32) / 255.0
    roi = frame[fy0:fy1, fx0:fx1].astype(np.float32)
    blended = alpha * sp[..., :3].astype(np.float32) + (1 - alpha) * roi
    frame[fy0:fy1, fx0:fx1] = np.clip(blended, 0, 255).astype(np.uint8)
    return frame