"""Representation baselines per (model, skill): RankMe of the image tokens entering the language model, RankMe and
the nuclear-to-Frobenius norm ratio of the decision token after the first language-model layer, and MIR."""
import gc, time

import numpy as np
import torch

from .common import jl_append, jl_rows
from .data import distinct_skills, load_skill_items
from .model import build_inputs, image_token_id, load_frozen, prep_images, render_prompt

SPEC5 = ("log_mass", "nuc_frob", "rankme", "top1", "spec_entropy")

def _fid(X, Y, eps=0.0):
    """Frechet distance between two token clouds -- the FID term inside MIR."""
    X = np.asarray(X, np.float64); Y = np.asarray(Y, np.float64)
    nx, ny = X.shape[0], Y.shape[0]
    if nx < 3 or ny < 3 or X.shape[1] != Y.shape[1]: return float("nan")
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    diff = float(((mx - my) ** 2).sum())
    tr_x = float((Xc * Xc).sum() / (nx - 1))
    tr_y = float((Yc * Yc).sum() / (ny - 1))
    C = Xc @ Yc.T
    M = (C.T @ C) / ((nx - 1.0) * (ny - 1.0))
    try:
        ev = np.linalg.eigvalsh((M + M.T) / 2.0)
    except np.linalg.LinAlgError:
        return float("nan")
    tr_sqrt = float(np.sqrt(np.clip(ev, 0.0, None)).sum())
    return max(diff + tr_x + tr_y - 2.0 * tr_sqrt, 0.0)


def _lower_median(A, axis=0):
    """torch.median takes the LOWER of the two middle values for even n; np.median averages them."""
    k = (A.shape[axis] - 1) // 2
    return np.partition(A, k, axis=axis).take(k, axis=axis)


def _drop_norm_outliers(X, k=3.0):
    """MIR's omega, exactly as mir_util.replace_outliers_with_median_l2 defines it: centre on the MEDIAN norm (not the
    mean), 3 x std with ddof=1, and replace each outlier row with the element-wise median row taken over ALL rows."""
    if X.shape[0] < 5: return X
    n = np.linalg.norm(X, axis=1)
    med, s = _lower_median(n), n.std(ddof=1)
    if not (s > 0): return X
    bad = np.abs(n - med) > k*s
    if not bad.any(): return X
    X = X.copy(); X[bad] = _lower_median(X, axis=0)
    return X


def _lam_stats(lam):
    """The 5 spectral summaries from eigenvalues."""
    lam = np.asarray(lam, np.float64)
    lam = lam[lam > 1e-12]
    if lam.size < 3: return [float("nan")] * 5
    tot = float(lam.sum()); p = lam / tot
    return [float(np.log(lam).sum()),
            float(np.sqrt(lam).sum() / np.sqrt(tot)),
            float(np.exp(-(p * np.log(p)).sum())),
            float(lam.max() / tot),
            float(-(p * np.log(p)).sum() / np.log(lam.size))]


def _spec5_np(X):
    """ITEM-mode spectrum of an (n_items x d) matrix -- the same 5 metrics, on CPU."""
    X = np.asarray(X, np.float64)
    if X.ndim != 2 or X.shape[0] < 4 or X.shape[1] < 2: return [float("nan")] * 5
    if not np.isfinite(X).all(): return [float("nan")] * 5
    Xc = X - X.mean(0, keepdims=True)
    G = Xc @ Xc.T if Xc.shape[0] <= Xc.shape[1] else Xc.T @ Xc
    try: lam = np.linalg.eigvalsh((G + G.T) / 2.0)
    except np.linalg.LinAlgError: return [float("nan")] * 5
    return _lam_stats(np.clip(lam, 0.0, None))


@torch.no_grad()
def collect_representations(model, proc, device, items, profile_items=300):
    """One forward per item. MIR (Frechet distance between the scaled image and text tokens after the first
    language-model layer) is averaged over all items; the item-mode spectra use the first `profile_items` items."""
    img_id = image_token_id(model, proc)
    mir, img0, dec1, n_ok = [], [], [], 0
    for it in items:
        try:
            inputs = build_inputs(proc, render_prompt(it), prep_images(it), device)
            hs = model(**inputs, output_hidden_states=True).hidden_states
            ids = inputs.get("input_ids")
            if ids is None: continue
            lang0 = min(1, len(hs) - 1)
            imask = (ids[0] == img_id) if img_id is not None else torch.zeros_like(ids[0], dtype=torch.bool)
            tmask = ~imask
            if imask.sum() < 3 or tmask.sum() < 3:
                imask = None
            if imask is not None:
                h = hs[lang0][0]
                vnp = h[imask].float().cpu().numpy(); tnp = h[tmask].float().cpu().numpy()
                a = 1.0 / (np.linalg.norm(tnp, axis=1).mean() + 1e-9)
                f = _fid(_drop_norm_outliers(a * vnp), _drop_norm_outliers(a * tnp))
                if f == f: mir.append(f)
            if len(dec1) < profile_items:
                h0, h1 = hs[0][0], hs[lang0][0]
                img0.append((h0[imask].float().mean(0).cpu().numpy() if imask is not None
                             else np.full(h0.shape[1], np.nan, "float32")).astype("float16"))
                dec1.append(h1[-1].float().cpu().numpy().astype("float16"))
            n_ok += 1
            del hs, inputs
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        except Exception as e:
            print("   item failed:", it.get("id"), type(e).__name__, str(e)[:70])
    if not n_ok: raise RuntimeError("no probe items succeeded")
    s_img, s_dec = _spec5_np(np.stack(img0)), _spec5_np(np.stack(dec1))
    return dict(n_items=n_ok, rankme_img=s_img[SPEC5.index("rankme")], rankme_dec=s_dec[SPEC5.index("rankme")],
                nuc_frob=s_dec[SPEC5.index("nuc_frob")], mir_lang0=float(np.mean(mir)) if mir else float("nan"))


def run_representations(cfg, models, benches):
    """Resumable: rows already in cfg["representations_out"] are skipped."""
    path, rc = cfg["representations_out"], cfg["representations"]
    done = {(r["model"], r["benchmark"], r["skill"]) for r in jl_rows(path) if r.get("ok")}
    print(f"representations | resuming: {len(done)} cells done -> {path}")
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
            if len(items) < int(rc["min_items"]):
                print(f"  [{mk}/{b}/{s}] {len(items)} items < min_items -> skip"); continue
            t1 = time.time()
            try: rec = collect_representations(model, proc, device, items, int(rc["profile_items"]))
            except Exception as e:
                print(f"  [{mk}/{b}/{s}] failed: {type(e).__name__}: {str(e)[:70]}"); continue
            jl_append(path, dict(model=mk, benchmark=b, skill=s, ok=True, **rec))
            print(f"  [{mk}/{b}/{s}] n={rec['n_items']} MIR={rec['mir_lang0']:.3f} ({time.time()-t1:.0f}s)")
            gc.collect()
        del model, proc; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    print("\nrepresentations ->", path)
