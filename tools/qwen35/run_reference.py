"""Runs reference.py on the Colab VM for the prompts in PROMPTS.

Each run is a subprocess on the CPU, so that nothing in the notebook kernel
holds the TPU. Upload with scripts/colab-qwen35.sh, then
`colab exec -s tpu -f tools/qwen35/run_reference.py`.
"""

import os
import subprocess

CHECKPOINT = "/content/Qwen3.5-2B"
SCRIPT = "/content/qwen35-tools/qwen35/reference.py"
PROMPTS_FILE = "/content/qwen35-tools/qwen35/prompts.txt"

env = dict(os.environ, PJRT_DEVICE="CPU", JAX_PLATFORMS="cpu")
with open(PROMPTS_FILE) as f:
    for line in f:
        line = line.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        tokens, prompt = line.split("\t", 1)
        print("=== prompt:", prompt[:60], flush=True)
        r = subprocess.run(["python3", SCRIPT, CHECKPOINT, prompt, tokens],
                           capture_output=True, text=True, env=env)
        print(r.stdout[-4000:], r.stderr[-1500:] if r.returncode else "", flush=True)
