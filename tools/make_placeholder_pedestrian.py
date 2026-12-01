import cv2
import numpy as np
from pathlib import Path

W, H = 200, 500
img = np.zeros((H, W, 4), np.uint8)          # BGRA, fully transparent
body = (40, 60, 200, 255)                    # reddish, fully opaque

cv2.circle(img, (100, 60), 40, body, -1, cv2.LINE_AA)            # head
cv2.rectangle(img, (55, 110), (145, 300), body, -1, cv2.LINE_AA) # body
cv2.rectangle(img, (60, 300), (95, 499), body, -1, cv2.LINE_AA)  # left leg
cv2.rectangle(img, (105, 300), (140, 499), body, -1, cv2.LINE_AA)# right leg

out = Path("assets/pedestrians/placeholder_01.png")
out.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(out), img)
print("saved", out)