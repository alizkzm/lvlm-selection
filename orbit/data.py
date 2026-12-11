"""BLINK, MMMU and ScienceQA items per skill, and the OpenVLM leaderboard ground truth."""
import ast, json, os, re

import numpy as np
from PIL import Image, ImageFile

from .common import LETTERS

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True
IMAGE_DIR = os.path.join("cache", "images")

BENCH = {
  "MMMU":       dict(hf="MMMU/MMMU", config="__perskill__", split="validation",
                     cat="__config__",     img=["image_1"], q="question", choices="options", ans="answer"),
  "ScienceQA":  dict(hf="lmms-lab/ScienceQA", config="ScienceQA-IMG", split="test",
                     cat="category",       img=["image"],   q="question", choices="choices", ans="answer"),
  "BLINK":      dict(hf="BLINK-Benchmark/BLINK", config="__perskill__", split="val",
                     cat="__config__", img=["image_1","image_2","image_3","image_4"],
                     q="question", choices="choices", ans="answer"),
}

BLINK_CONFIGS = ["Counting","Relative_Depth","Spatial_Relation","Object_Localization",
  "Relative_Reflectance","Forensic_Detection","Visual_Similarity","Art_Style","Jigsaw",
  "Multi-view_Reasoning","Visual_Correspondence","Semantic_Correspondence","Functional_Correspondence"]


# ---------------------------------------------------------------- ground truth
GT_ALL = {}


def load_gt(selected_path, full_path, alias):
    """Per-skill leaderboard accuracy {model: {"<skill> (<benchmark>)": acc}}; models missing from the selected file
    are filled from the full dump under their leaderboard name (`alias`)."""
    GT_ALL.clear()
    GT_ALL.update(json.load(open(selected_path, encoding="utf-8")))
    full = json.load(open(full_path, encoding="utf-8")).get("results", {})
    for hub_key, src in alias.items():
        if hub_key in GT_ALL and GT_ALL[hub_key]: continue
        d = full.get(src)
        if not d: continue
        flat = {f"{s} ({b})": v for b, sk in d.items() for s, v in sk.items()}
        if flat: GT_ALL[hub_key] = flat
    return GT_ALL


def skill_bench(skill):
    m = re.search(r"\(([^)]+)\)\s*$", skill); return m.group(1) if m else None


def gt_for(model, bench):
    d = GT_ALL.get(model, {})
    return {re.sub(r"\s*\([^)]*\)\s*$","",k).strip(): v for k,v in d.items() if skill_bench(k)==bench}


def bench_skills_gt(bench):
    ks=set()
    for m,d in GT_ALL.items():
        for k in d:
            if skill_bench(k)==bench: ks.add(re.sub(r"\s*\([^)]*\)\s*$","",k).strip())
    return sorted(ks)


# ---------------------------------------------------------------- items
def _to_pil(im):
    import io
    if im is None: return None
    if hasattr(im, "convert"): return im
    if isinstance(im, dict):
        try:
            if im.get("bytes"): return Image.open(io.BytesIO(im["bytes"]))
            if im.get("path"):  return Image.open(im["path"])
        except Exception: return None
        return None
    if isinstance(im, str) and os.path.exists(im):
        try: return Image.open(im)
        except Exception: return None
    return None


def _cache_ok(p):
    """A cached PNG is only reusable if it exists AND actually decodes."""
    if not os.path.exists(p) or os.path.getsize(p) == 0: return False
    try:
        with Image.open(p) as im: im.verify()
        return True
    except Exception:
        try: os.remove(p)
        except OSError: pass
        return False


def _img_paths(ex, keys, cache, uid):
    """uid MUST be unique per dataset row."""
    out=[]
    for k in keys:
        v=ex.get(k)
        if v is None: continue
        vs=v if isinstance(v,list) else [v]
        for j,im in enumerate(vs):
            pim=_to_pil(im)
            if pim is None: continue
            p=os.path.join(cache, f"{uid}_{k}_{j}.png")
            if not _cache_ok(p):
                tmp = p + ".tmp"
                try:
                    pim.convert("RGB").save(tmp, "PNG")
                    os.replace(tmp, p)
                except Exception:
                    try: os.remove(tmp)
                    except OSError: pass
                    continue
            out.append(p)
    return out


def _cnorm(s):
    """Casefold to alphanumerics so 'Code Reasoning', 'code_reasoning' and 'Code-Reasoning' all agree."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _choices(ex, spec):
    c=spec["choices"]
    if c is None: return ["yes","no"]
    if isinstance(c,str):
        v=ex.get(c)
        if isinstance(v,str):
            try: v=ast.literal_eval(v)
            except Exception: v=[v]
        return [str(x) for x in (v or [])]
    return [str(ex[k]) for k in c if ex.get(k) not in (None,"","nan")]


def _answer_idx(ex, choices, spec):
    a=ex.get(spec["ans"])
    if isinstance(a,(int,np.integer)):
        return int(a) if 0<=int(a)<len(choices) else 0
    a=str(a).strip()
    m=re.match(r"^\(?([A-H])\)?", a)
    if m and LETTERS.index(m.group(1))<len(choices): return LETTERS.index(m.group(1))
    if a in choices: return choices.index(a)
    al=a.lower()
    for i,c in enumerate(choices):
        if str(c).lower()==al: return i
    return 0


def _mk_item(ex, spec, bench, skill, i, cache):
    uid = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{bench}_{skill}_{i}")
    imgs=_img_paths(ex, spec["img"], cache, uid)
    if not imgs: return None
    ch=_choices(ex, spec)
    if len(ch)<2: return None
    return dict(id=f"{bench}:{skill}:{i}", image_path=imgs if len(imgs)>1 else imgs[0],
                question=str(ex.get(spec["q"],"")), option_values=ch, answer_idx=_answer_idx(ex, ch, spec))


MMMU_GROUPS = {
  "Art & Design": ["Art","Art_Theory","Design","Music"],
  "Business": ["Accounting","Economics","Finance","Manage","Marketing"],
  "Science": ["Biology","Chemistry","Geography","Math","Physics"],
  "Health & Medicine": ["Basic_Medical_Science","Clinical_Medicine",
                        "Diagnostics_and_Laboratory_Medicine","Pharmacy","Public_Health"],
  "Humanities & Social Science": ["History","Literature","Sociology","Psychology"],
  "Tech & Engineering": ["Agriculture","Architecture_and_Engineering","Computer_Science",
                         "Electronics","Energy_and_Power","Materials","Mechanical_Engineering"],
}


def _skill_configs(bench, skill):
    """HF config name(s) backing one GT skill. Returns a LIST: MMMU broad categories span several."""
    if bench=="BLINK":
        return [next((c for c in BLINK_CONFIGS if c.replace("_"," ").lower()==skill.replace("_"," ").lower()
                      or c.lower()==skill.lower()), skill)]
    if bench=="MMMU":
        if skill.startswith("FG-"): return [skill[3:]]
        if skill in MMMU_GROUPS:    return list(MMMU_GROUPS[skill])
        return [skill]
    return [skill]


CACHE_BENCH = {}


def _load_bench(bench):
    """All items of every skill of `bench`, as {skill: [item]}; images are cached as PNG under IMAGE_DIR."""
    if bench in CACHE_BENCH: return CACHE_BENCH[bench]
    from datasets import load_dataset
    spec = BENCH[bench]; cache = os.path.join(IMAGE_DIR, bench); os.makedirs(cache, exist_ok=True)
    want = set(benchmark_skills(bench)) - aggregate_skills(bench); buckets = {s: [] for s in want}
    if spec["config"] == "__perskill__":
        dscache = {}
        for skill in sorted(want):
            per = []
            for cfg in _skill_configs(bench, skill):
                if cfg not in dscache:
                    try: dscache[cfg] = load_dataset(spec["hf"], cfg, split=spec["split"])
                    except Exception as e:
                        print(f"    {bench}/{skill} ({cfg}): {type(e).__name__}: {str(e)[:60]}")
                        dscache[cfg] = None
                ds = dscache[cfg]
                if ds is None: continue
                got = []
                for i, ex in enumerate(ds):
                    it = _mk_item(ex, spec, bench, f"{skill}|{cfg}", i, cache)
                    if it: got.append(it)
                per.append(got)
            r = 0
            while any(r < len(g) for g in per):
                for g in per:
                    if r < len(g): buckets[skill].append(g[r])
                r += 1
    else:
        ds = load_dataset(spec["hf"], spec["config"], split=spec["split"])
        route = {_cnorm(s): s for s in want}
        for i, ex in enumerate(ds):
            t = route.get(_cnorm(str(ex.get(spec["cat"], "")).strip()))
            if t is not None:
                it = _mk_item(ex, spec, bench, "row", i, cache)
                if it: buckets[t].append(it)
    CACHE_BENCH[bench] = {k: v for k, v in buckets.items() if v}
    print(f"  [{bench}] loaded {sum(len(v) for v in CACHE_BENCH[bench].values())} items over {len(CACHE_BENCH[bench])} skills")
    return CACHE_BENCH[bench]


def aggregate_skills(bench):
    """Ground-truth skills that are roll-ups over other skills of the same benchmark."""
    return set(MMMU_GROUPS) if bench == "MMMU" else set()


def distinct_skills(bench):
    """The skills used everywhere: ground-truth skills minus roll-ups, so each item is scored once."""
    agg = aggregate_skills(bench)
    return [s for s in bench_skills_gt(bench) if s not in agg]


def load_skill_items(bench, skill):
    return _load_bench(bench).get(skill, [])


BLINK_SKILLS = ["Counting","Relative_Depth","Spatial_Relation","Object_Localization","Relative_Reflectance",
  "Forensic_Detection","Visual_Similarity","Art_Style","Jigsaw","Multi-view_Reasoning",
  "Visual_Correspondence","Semantic_Correspondence","Functional_Correspondence"]


def benchmark_skills(bench):
    """Skill names for a benchmark."""
    if bench == "BLINK": return list(BLINK_SKILLS)
    ex=next((m for m in GT_ALL if gt_for(m,bench)), None)
    return sorted(gt_for(ex,bench).keys()) if ex else []
