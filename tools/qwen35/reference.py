"""Reference generation with Hugging Face transformers, in float32 on the CPU.

Usage: reference.py DIR PROMPT [NEW_TOKENS]

Prints the same lines as the `generate` example of the `qwen35` crate, so
the two outputs can be compared. DIR is a downloaded Qwen3.5 checkpoint.
"""

import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    path, prompt = sys.argv[1], sys.argv[2]
    new_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    model.eval()
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
    with torch.no_grad():
        first = model(ids).logits[0, -1]
        out = model.generate(ids, max_new_tokens=new_tokens, do_sample=False)
    tokens = out[0, ids.shape[1]:].tolist()
    print("prompt ids:", ids[0].tolist())
    print("tokens:", tokens)
    print("text:", repr(tokenizer.decode(tokens)))
    top = torch.topk(first, 5)
    print("top5:", " ".join(f"{i}:{v:.3f}" for v, i in zip(top.values.tolist(), top.indices.tolist())))


main()
