"""The versions of an item: the cyclic shifts of its options and the swap or rotation of its candidate images."""
import re

PERM_MAX_K = 5

def _view(it, card, pos, t=None, imgs=None, **changes):
    """One version of item `it`; `pos[c]` is where the version shows original option c, and `_imgs` replaces the
    item's images."""
    v = dict(it, **changes)
    if imgs is not None: v["_imgs"] = imgs
    return dict(card=card, t=t, pos=pos, item=v, imgs=imgs)


def _card_reorder(it, imgs, ctx):
    o = it["option_values"]; K = len(o)
    if K > PERM_MAX_K: return []
    return [_view(it, "reorder", [(c + r) % K for c in range(K)], t=r / K,
                  option_values=[o[(k - r) % K] for k in range(K)]) for r in range(1, K)]


_ORD = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4}


def _option_images(it, n_img):
    """option index -> image index, for options that name one image ('the second image', 'Image 3')."""
    out = {}
    for k, v in enumerate(it["option_values"]):
        s = str(v).lower(); hit = set()
        for w, j in _ORD.items():
            if re.search(rf"\b{w}\s+(image|picture)\b", s): hit.add(j)
        for d in re.findall(r"\b(?:image|picture)\s*#?\s*([1-9])\b", s): hit.add(int(d) - 1)
        if len(hit) == 1 and next(iter(hit)) < n_img: out[k] = next(iter(hit))
    return out if len(set(out.values())) == len(out) else {}


def _card_cand_swap(it, imgs, ctx):
    """Exchange the images two options point to: the answer moves between those two options."""
    m = _option_images(it, len(imgs))
    if len(m) < 2: return []
    a, b = sorted(m)[:2]; new = list(imgs); new[m[a]], new[m[b]] = imgs[m[b]], imgs[m[a]]
    pos = list(range(len(it["option_values"]))); pos[a], pos[b] = b, a
    return [_view(it, "cand_swap", pos, imgs=new)]


def _card_cand_rotate(it, imgs, ctx):
    """Rotate the images of three or more pointed-to candidates: the answer follows the cycle."""
    m = _option_images(it, len(imgs))
    if len(m) < 3: return []
    ks = sorted(m); new = list(imgs); pos = list(range(len(it["option_values"])))
    for j, k in enumerate(ks):
        nxt = ks[(j + 1) % len(ks)]
        new[m[nxt]] = imgs[m[k]]; pos[k] = nxt
    return [_view(it, "cand_rotate", pos, imgs=new)]


VERSIONS = dict(reorder=_card_reorder, cand_swap=_card_cand_swap, cand_rotate=_card_cand_rotate)
