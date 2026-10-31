"""Reference generation from an image and a prompt with transformers, in
float32 on the CPU.

Usage: reference_image.py DIR IMAGE PROMPT [NEW_TOKENS]

The text is `<|vision_start|><|image_pad|><|vision_end|>PROMPT`, which the
processor expands to one placeholder per image token; prints the lines of
the `generate` example of the `qwen35` crate (`--image IMAGE`).
"""

import sys

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


def main() -> None:
    path, image_path, prompt = sys.argv[1], sys.argv[2], sys.argv[3]
    new_tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    processor = AutoProcessor.from_pretrained(path)
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.float32)
    model.eval()
    image = Image.open(image_path).convert("RGB")
    text = "<|vision_start|><|image_pad|><|vision_end|>" + prompt
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    grid = inputs["image_grid_thw"][0].tolist()
    print(f"image {image.width}x{image.height}: {grid[1]}x{grid[2]} patches, "
          f"{grid[1] * grid[2] // 4} tokens")
    with torch.no_grad():
        first = model(**inputs).logits[0, -1]
        out = model.generate(**inputs, max_new_tokens=new_tokens, do_sample=False)
    tokens = out[0, inputs["input_ids"].shape[1]:].tolist()
    print("tokens:", tokens)
    print("text:", repr(processor.decode(tokens)))
    top = torch.topk(first, 5)
    print("top5:", " ".join(f"{i}:{v:.3f}" for v, i in zip(top.values.tolist(), top.indices.tolist())))


main()
