"""Which versions apply to how many items, and the forward passes per model, before any GPU time."""
import os, sys

import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from _setup import setup
from orbit.common import LETTERS
from orbit.data import distinct_skills, load_skill_items
from orbit.versions import VERSIONS


def main():
    cfg, _, _, benches = setup(__doc__)
    rows = []
    for b in benches:
        for s in distinct_skills(b):
            items = load_skill_items(b, s)
            if len(items) < int(cfg["min_items"]): continue
            cap = cfg.get("max_items"); its = items[:int(cap)] if cap else items
            for i, it in enumerate(its):
                K = len(it["option_values"])
                if K < 2 or K > len(LETTERS): continue
                n_img = len(it["image_path"]) if isinstance(it["image_path"], list) else 1
                stub = [Image.new("RGB", (16, 16))] * n_img
                r = dict(benchmark=b, skill=s, views=1)
                for c in cfg["versions"]:
                    r[c] = len(VERSIONS[c](it, stub, dict(items=its, i=i))); r["views"] += r[c]
                rows.append(r)
    df = pd.DataFrame(rows)
    if df.empty: print("no items"); return
    print("share of items each version applies to (%):")
    print(df.groupby("benchmark")[list(cfg["versions"])].apply(lambda g: (g > 0).mean() * 100).round(0).to_string())
    per = df.groupby("benchmark").agg(skills=("skill", "nunique"), items=("views", "size"),
                                      views_per_item=("views", "mean"), prefills=("views", "sum"))
    print("\nforward passes per model:"); print(per.round(1).to_string())
    print(f"total per model: {int(df['views'].sum())} prefills over {len(df)} items")


if __name__ == "__main__":
    main()
