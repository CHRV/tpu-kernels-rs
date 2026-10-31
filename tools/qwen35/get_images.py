"""Downloads the test image to /content/images and makes the sizes the
checks use: `cat.jpg` as published (resized by the processor) and
`cat_448x320.png`, already a multiple of 32 pixels (not resized)."""

import os
import urllib.request

from PIL import Image

URL = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg"
os.makedirs("/content/images", exist_ok=True)
urllib.request.urlretrieve(URL, "/content/images/cat.jpg")
image = Image.open("/content/images/cat.jpg").convert("RGB")
print("cat.jpg", image.size)
image.resize((448, 320), Image.BICUBIC).save("/content/images/cat_448x320.png")
print("cat_448x320.png (448, 320)")
