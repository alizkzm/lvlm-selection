"""Loading a frozen LVLM, the multiple-choice prompt, and the answer-letter distribution at the last position."""
import torch

from .common import LETTERS

MAX_IMAGE_PX = 1048576

def render_prompt(it):
    if it.get("_prompt") is not None: return it["_prompt"]
    lines = [f"{LETTERS[i]}) {v}" for i, v in enumerate(it["option_values"])]
    return f"{it['question']}\n" + "\n".join(lines) + "\nAnswer with a single letter."


def quiet_generation_config(model):
    """Strip decoding flags that conflict with our fixed greedy setup."""
    gc_ = getattr(model, "generation_config", None)
    if gc_ is None: return
    gc_.max_length = None
    gc_.do_sample = False
    for flag in ("temperature", "top_p", "top_k", "typical_p", "penalty_alpha",
                 "epsilon_cutoff", "eta_cutoff", "num_beams"):
        if getattr(gc_, flag, None) is not None:
            setattr(gc_, flag, None)
    gc_.num_beams = 1


def load_frozen(repo):
    import torch, transformers
    proc = transformers.AutoProcessor.from_pretrained(repo, trust_remote_code=True)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, err = None, None
    for cls in ("AutoModelForImageTextToText", "AutoModelForVision2Seq", "AutoModelForCausalLM", "AutoModel"):
        C = getattr(transformers, cls, None)
        if C is None: continue
        _dm = {"": 0} if torch.cuda.is_available() else None
        def _load():
            try:
                return C.from_pretrained(repo, torch_dtype=dtype, device_map=_dm, trust_remote_code=True)
            except torch.cuda.OutOfMemoryError:
                return C.from_pretrained(repo, torch_dtype=dtype, device_map="auto", trust_remote_code=True)
        try:
            model = _load(); break
        except (ValueError, KeyError) as e:
            err = e
    if model is None: raise RuntimeError(f"could not load {repo}: {err}")
    model.eval()
    quiet_generation_config(model)
    return model, proc, device


def prep_images(it):
    from PIL import Image
    if it.get("_imgs") is not None: return list(it["_imgs"])
    paths = it["image_path"] if isinstance(it["image_path"], list) else [it["image_path"]]
    side = int(MAX_IMAGE_PX ** 0.5)
    imgs = []
    for p in paths:
        try:
            im = Image.open(p); im.load(); im = im.convert("RGB")
        except Exception:
            continue
        im.thumbnail((side, side)); imgs.append(im)
    if not imgs: raise ValueError(f"no readable image for {it.get('id')}")
    return imgs


def build_inputs(proc, text, images, device):
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": text}]
    prompt = proc.apply_chat_template([{"role": "user", "content": content}],
                                      add_generation_prompt=True, tokenize=False)
    enc = proc(text=prompt, images=images, return_tensors="pt")
    return {k: v.to(device) for k, v in enc.items()}


def image_token_id(model, proc):
    for obj in (getattr(model, "config", None), model):
        for attr in ("image_token_id", "image_token_index"):
            v = getattr(obj, attr, None)
            if isinstance(v, int): return v
    tok = getattr(proc, "tokenizer", proc)
    for t in ("<image>", "<|image_pad|>", "<image_placeholder>"):
        tid = tok.convert_tokens_to_ids(t)
        if tid is not None and tid >= 0 and tid != getattr(tok, "unk_token_id", -1): return tid
    return None


_LID = {}


def _letter_id_sets(tok, K):
    """Token ids that can spell each answer letter at the decision position."""
    key = (id(tok), K)
    if key not in _LID:
        sets = []
        for L in LETTERS[:K]:
            s = set()
            for cand in (" " + L, L):
                try:
                    e = tok.encode(cand, add_special_tokens=False)
                    if e: s.add(int(e[-1]))
                except Exception: pass
            sets.append(sorted(s) or [int(getattr(tok, "unk_token_id", 0) or 0)])
        _LID[key] = sets
    return _LID[key]


def _letter_logp(z, tok, K):
    """log-softmax over the K answer letters, from last-position vocabulary logits z."""
    zz = torch.stack([torch.logsumexp(z[torch.as_tensor(s, device=z.device)], 0)
                      for s in _letter_id_sets(tok, K)])
    return torch.log_softmax(zz.float(), 0).double().cpu().numpy()


def _letter_first(z, tok, K):
    """1 if the UNRESTRICTED top token is an answer letter."""
    top = int(torch.argmax(z))
    return int(any(top in s for s in _letter_id_sets(tok, K)))


_FWD_KW = {}


def _hf_forward(model, inputs):
    """Prefill-only forward."""
    key = id(model)
    variants = [dict(use_cache=False, logits_to_keep=1), dict(use_cache=False, num_logits_to_keep=1),
                dict(use_cache=False), {}]
    if key in _FWD_KW: variants = [_FWD_KW[key]] + [v for v in variants if v != _FWD_KW[key]]
    err = None
    for kw in variants:
        try:
            out = model(**inputs, **kw); _FWD_KW[key] = kw
            return out
        except (TypeError, ValueError) as e:
            err = e
    raise err


def tokenizer_of(proc):
    return getattr(proc, "tokenizer", proc)


@torch.no_grad()
def last_logits(model, proc, device, it, imgs=None):
    """Last-position vocabulary logits for render_prompt(it)."""
    inputs = build_inputs(proc, render_prompt(it), imgs if imgs is not None else prep_images(it), device)
    lg = getattr(_hf_forward(model, inputs), "logits", None)
    if lg is None: raise RuntimeError("forward returned no logits")
    return lg[0, -1].float()
