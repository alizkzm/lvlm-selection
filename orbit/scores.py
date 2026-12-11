"""Per-skill scores from the views and representation passes: Orbit, the aligned-entropy diagnosis, and the
uncertainty, representation and peer baselines. Every score column is oriented so that higher predicts higher accuracy."""
import collections

import numpy as np
import pandas as pd

from .common import jl_rows

VERSIONS = ("reorder", "cand_swap", "cand_rotate")


def P(lp):
    p = np.exp(np.asarray(lp, float) - np.max(lp)); return p / p.sum()


def aligned(it, cards=VERSIONS):
    """Base distribution plus the aligned versions of `cards`, on the options every version defines, each renormalised
    there: row g is q_g, the version's distribution mapped back to the original options."""
    K = it["K"]; Q, M = [P(it["lp0"])], [np.ones(K, bool)]
    for v in sorted(it["views"], key=lambda v: (v["card"], v["t"] if v["t"] is not None else 0)):
        if v["card"] not in cards or v["pos"] is None: continue
        p = P(v["lp"])
        q = np.array([p[j] if j is not None and 0 <= j < len(p) else np.nan for j in v["pos"]])
        Q.append(np.nan_to_num(q)); M.append(np.isfinite(q))
    if len(Q) == 1: return None
    m = np.logical_and.reduce(M)
    if m.sum() < 2: return None
    return np.stack([(q * m) / max((q * m).sum(), 1e-300) for q in Q])[:, m]


def Hn(q):
    k = len(q); q = q[q > 0]
    return float(-(q * np.log(q)).sum() / np.log(k)) if k > 1 else 0.0


def item_scores(Qn):
    """Orbit score S = sum_c prod_g q_g(c), and the aligned-entropy split T = U + V (entropy normalised by log K)."""
    S = float(np.prod(Qn, 0).sum())
    T = Hn(Qn.mean(0)); U = float(np.mean([Hn(q) for q in Qn])); V = max(T - U, 0.0)
    return S, T, U, V


def peer_spectral(A, Kv):
    M = A.shape[0]; G = np.full((M, M), np.nan)
    for a in range(M):
        for c in range(a + 1, M): G[a, c] = G[c, a] = float(np.mean((Kv * (A[a] == A[c]) - 1.0) / (Kv - 1.0)))
    H = G.copy(); off = ~np.eye(M, dtype=bool)
    u = np.sqrt(np.clip(np.nanmean(np.where(off, H, np.nan), 1), 1e-6, None))
    for _ in range(200):
        np.fill_diagonal(H, u ** 2); w, V = np.linalg.eigh((H + H.T) / 2.0)
        v = V[:, -1] * np.sqrt(max(w[-1], 0.0))
        if (v < 0).sum() > (v > 0).sum(): v = -v
        if np.max(np.abs(v - u)) < 1e-8: u = v; break
        u = v
    return u, G


def peer_ds(A, Kv, init, iters=200, tol=1e-7):
    M, n = A.shape; th = np.clip(np.nan_to_num(np.asarray(init, float), nan=0.6), 0.05, 0.95)
    Kmax = int(Kv.max()); valid = np.arange(Kmax)[None, :] < Kv[:, None]
    def post(th, drop=None):
        L = np.zeros((n, Kmax)); lt = np.log(th); lwr = np.log(1.0 - th)
        for m in range(M):
            if m == drop: continue
            wrong = lwr[m] - np.log(Kv - 1.0); L += wrong[:, None]; L[np.arange(n), A[m]] += lt[m] - wrong
        L[~valid] = -np.inf; L -= L.max(1, keepdims=True); Q = np.exp(L); Q /= Q.sum(1, keepdims=True)
        return Q
    for _ in range(iters):
        Q = post(th); new = np.clip([float(np.mean(Q[np.arange(n), A[m]])) for m in range(M)], 0.02, 0.98)
        done = np.max(np.abs(new - th)) < tol; th = new
        if done: break
    return np.array([float(np.mean(post(th, drop=m)[np.arange(n), A[m]])) for m in range(M)])


def peer_plurality(A, Kv):
    M, n = A.shape; out = np.zeros(M)
    for m in range(M):
        hits = []
        for i in range(n):
            cnt = np.bincount(np.delete(A[:, i], m), minlength=int(Kv[i])); top = np.flatnonzero(cnt == cnt.max())
            hits.append(float(A[m, i] in top) / len(top))
        out[m] = np.mean(hits)
    return out


def load_views(path, sig=None):
    """Latest row per (model, benchmark, skill) of a views file (only rows made under `sig`, if given)."""
    cells = {}
    for r in jl_rows(path):
        if r.get("ok") and "items" in r and (sig is None or r.get("sig") == sig):
            cells[(r["model"], r["benchmark"], r["skill"])] = r
    return cells


def load_representations(path):
    rows = [r for r in jl_rows(path) if r.get("ok")]
    if not rows: return pd.DataFrame(columns=["model", "benchmark", "skill", "rankme_img", "rankme_dec", "nuc_frob", "mir"])
    df = pd.DataFrame(rows).drop_duplicates(["model", "benchmark", "skill"], keep="last")
    df["mir"] = -df["mir_lang0"]
    return df[["model", "benchmark", "skill", "rankme_img", "rankme_dec", "nuc_frob", "mir"]]


def skill_table(cells, GT, models, reps=None):
    """One row per (model, benchmark, skill) that has a leaderboard accuracy, with every score."""
    rows = []
    for (m, b, s), r in cells.items():
        if m not in models or f"{s} ({b})" not in GT.get(m, {}): continue
        f = dict(model=m, benchmark=b, skill=s, accuracy=float(GT[m][f"{s} ({b})"]), n_items=len(r["items"]))
        acc = collections.defaultdict(list)
        for it in r["items"]:
            p0 = P(it["lp0"])
            acc["nll"].append(float(np.log(p0.max()))); acc["entropy"].append(1 - Hn(p0)); acc["confidence"].append(float(p0.max()))
            Qn = aligned(it)
            if Qn is None: continue
            S, T, U, V = item_scores(Qn)
            acc["orbit"].append(S); acc["T"].append(T); acc["U"].append(U); acc["V"].append(V)
        for k, v in acc.items(): f[k] = float(np.mean(v))
        rows.append(f)
    D = pd.DataFrame(rows)
    peer = []
    for (b, s), g in D.groupby(["benchmark", "skill"]):
        ms = list(g.model)
        ids = sorted(set.intersection(*[{it["id"] for it in cells[(m, b, s)]["items"]} for m in ms])); pos = {i: j for j, i in enumerate(ids)}
        A = np.zeros((len(ms), len(ids)), int); Kv = np.zeros(len(ids))
        for i, m in enumerate(ms):
            for it in cells[(m, b, s)]["items"]:
                if it["id"] in pos: A[i, pos[it["id"]]] = int(np.argmax(it["lp0"])); Kv[pos[it["id"]]] = it["K"]
        u, _ = peer_spectral(A, Kv); acc_u = np.array([np.mean(x + (1 - x) / Kv) for x in u])
        ds, pl = peer_ds(A, Kv, acc_u), peer_plurality(A, Kv)
        for i, m in enumerate(ms):
            peer.append(dict(model=m, benchmark=b, skill=s, plurality=pl[i], spectral=u[i], dawid_skene=ds[i]))
    D = D.merge(pd.DataFrame(peer), on=["model", "benchmark", "skill"])
    if reps is not None:
        D = D.merge(reps, on=["model", "benchmark", "skill"], how="left")
    return D.sort_values(["benchmark", "skill", "model"]).reset_index(drop=True)
