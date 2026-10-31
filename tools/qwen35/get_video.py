"""Makes a test video in /content/video: 16 frames of 448x320, a pan across
the test image (run get_images.py first), at 8 frames per second."""

import os

from PIL import Image

image = Image.open("/content/images/cat.jpg").convert("RGB")
os.makedirs("/content/video", exist_ok=True)
for i in range(16):
    left = i * (image.width - 640) // 15
    frame = image.crop((left, 0, left + 640, 457)).resize((448, 320), Image.BICUBIC)
    frame.save(f"/content/video/frame_{i:02}.png")
print("16 frames of 448x320 in /content/video")
