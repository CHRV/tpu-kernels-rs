"""Downloads the GSM8K test set (1319 problems, one JSON object per line) to
/content/gsm8k/test.jsonl, for `examples/gsm8k`."""

import os
import urllib.request

URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/master/"
    "grade_school_math/data/test.jsonl"
)
os.makedirs("/content/gsm8k", exist_ok=True)
urllib.request.urlretrieve(URL, "/content/gsm8k/test.jsonl")
with open("/content/gsm8k/test.jsonl") as f:
    print("test.jsonl:", sum(1 for _ in f), "problems")
