"""GPU pass: the answer-letter distribution of every item and of each of its versions, one row per (model, skill)."""
import gc, json, time

import numpy as np
import torch

from .common import LETTERS, jl_append, jl_rows
from .data import distinct_skills, load_skill_items
from .model import _letter_first, _letter_logp, last_logits, load_frozen, prep_images, tokenizer_of
from .versions import VERSIONS


@torch.no_grad()
def collect_views(model, proc, device, items, versions):
    """One (model, skill): base answer distribution + one distribution per version of every item."""
    tok = tokenizer_of(proc)
    r4 = lambda v: [round(float(x), 4) for x in v]
    out = []
    for i, it in enumerate(items):
        K = len(it["option_values"])
        if K < 2 or K > len(LETTERS): continue
        try:
            imgs = prep_images(it)
            z = last_logits(model, proc, device, it, imgs)
            lp0 = _letter_logp(z, tok, K); fmt = _letter_first(z, tok, K); del z
        except Exception as e:
            print("   item failed:", it.get("id"), type(e).__name__, str(e)[:70]); continue
        views, ctx = [], dict(items=items, i=i)
        for c in versions:
            try: made = VERSIONS[c](it, imgs, ctx)
            except Exception as e:
                print("   version failed:", c, it.get("id"), type(e).__name__, str(e)[:60]); continue
            for v in made:
                try:
                    Kv = len(v["item"]["option_values"])
                    z = last_logits(model, proc, device, v["item"], v["imgs"] if v["imgs"] is not None else imgs)
                    views.append(dict(card=c, t=v["t"], pos=v["pos"], lp=r4(_letter_logp(z, tok, Kv)))); del z
                except Exception as e:
                    print("   view failed:", c, it.get("id"), type(e).__name__, str(e)[:60])
        out.append(dict(id=it["id"], K=K, lp0=r4(lp0), fmt=int(fmt), views=views))
        if torch.cuda.is_available() and i % 16 == 15: torch.cuda.empty_cache()
    return out


def run_signature(cfg):
    return json.dumps([cfg.get("max_items"), cfg["perm_max_k"], list(cfg["versions"])])


def run_views(cfg, models, benches):
    """Resumable: rows already in cfg["views_out"] under the same settings are skipped."""
    path, sig = cfg["views_out"], run_signature(cfg)
    done = {(r["model"], r["benchmark"], r["skill"]) for r in jl_rows(path) if r.get("ok") and r.get("sig") == sig}
    print(f"views | resuming: {len(done)} cells done -> {path}")
    for mk in models:
        hf_id = cfg["models"][mk]
        todo = [(b, s) for b in benches for s in distinct_skills(b) if (mk, b, s) not in done]
        if not todo: print(f"== {mk}: done =="); continue
        print(f"\n==== {mk} ({hf_id}) -- {len(todo)} cells ====")
        try:
            t0 = time.time(); model, proc, device = load_frozen(hf_id)
            print(f"  loaded in {time.time()-t0:.0f}s")
        except Exception as e:
            print(f"  LOAD FAILED -> {type(e).__name__}: {str(e)[:110]}"); continue
        for b, s in todo:
            items = load_skill_items(b, s)
            if len(items) < int(cfg["min_items"]):
                print(f"  [{mk}/{b}/{s}] {len(items)} items < min_items -> skip"); continue
            cap = cfg.get("max_items"); its = items[:int(cap)] if cap else items
            t1 = time.time()
            try: rec = collect_views(model, proc, device, its, cfg["versions"])
            except Exception as e:
                print(f"  [{mk}/{b}/{s}] failed: {type(e).__name__}: {str(e)[:70]}"); continue
            if not rec: print(f"  [{mk}/{b}/{s}] no item succeeded"); continue
            jl_append(path, dict(model=mk, benchmark=b, skill=s, ok=True, sig=sig,
                                 n_skill=len(items), n_items=len(rec), items=rec))
            print(f"  [{mk}/{b}/{s}] n={len(rec)} views/item={np.mean([len(r['views']) for r in rec]):.1f} "
                  f"({time.time()-t1:.0f}s)")
            gc.collect()
        del model, proc; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    print("\nviews ->", path)
