"""Seeding, configuration and JSON-lines helpers."""
import json, os, random

import numpy as np
import torch
import yaml

LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H"]


def set_determinism(s=0):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def jl_rows(path):
    if not os.path.exists(path): return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try: out.append(json.loads(line))
            except json.JSONDecodeError: pass
    return out


def jl_append(path, r):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f: f.write(json.dumps(r) + "\n")
