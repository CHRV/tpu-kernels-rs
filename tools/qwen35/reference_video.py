"""Reference generation from a video and a prompt with transformers, in
float32 on the CPU.

Usage: reference_video.py DIR FRAMES_DIR FPS PROMPT [NEW_TOKENS]

The frames are the image files of FRAMES_DIR in name order, a source at FPS
frames per second; the processor samples them (2 per second) and expands
`<|vision_start|><|video_pad|><|vision_end|>PROMPT`. Prints the lines of
the `generate` example of the `qwen35` crate (`--video FRAMES_DIR --fps FPS`).
"""

import os
import sys

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.video_utils import VideoMetadata


def main() -> None:
    path, frames_dir, fps, prompt = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
    new_tokens = int(sys.argv[5]) if len(sys.argv) > 5 else 16
    names = sorted(n for n in os.listdir(frames_dir) if n.endswith((".png", ".jpg")))
    video = np.stack([np.array(Image.open(os.path.join(frames_dir, n)).convert("RGB")) for n in names])
    metadata = VideoMetadata(total_num_frames=len(names), fps=fps, frames_indices=list(range(len(names))))
    processor = AutoProcessor.from_pretrained(path)
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.float32)
    model.eval()
    text = "<|vision_start|><|video_pad|><|vision_end|>" + prompt
    inputs = processor(text=[text], videos=[video], video_metadata=[metadata], do_sample_frames=True,
                       return_tensors="pt")
    grid = inputs["video_grid_thw"][0].tolist()
    print(f"video of {len(names)} frames: {grid[0]} pairs of {grid[1]}x{grid[2]} patches, "
          f"{grid[1] * grid[2] // 4} tokens each; prompt of {inputs['input_ids'].shape[1]} tokens")
    with torch.no_grad():
        first = model(**inputs).logits[0, -1]
        out = model.generate(**inputs, max_new_tokens=new_tokens, do_sample=False)
    tokens = out[0, inputs["input_ids"].shape[1]:].tolist()
    print("tokens:", tokens)
    print("text:", repr(processor.decode(tokens)))
    top = torch.topk(first, 5)
    print("top5:", " ".join(f"{i}:{v:.3f}" for v, i in zip(top.values.tolist(), top.indices.tolist())))


main()
