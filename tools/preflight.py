"""Free disk space against the weights still to download, the largest cached repositories, and the HF token."""
import os, shutil, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from _setup import setup

# approximate size in billions of parameters, for the download estimate (bf16 = 2 bytes per parameter)
PARAMS_B = {"Qwen2-VL-2B": 2.0, "Qwen2-VL": 8.0, "Qwen2.5-VL-3B": 3.75, "Qwen2.5-VL": 8.29, "LLaVA-1.5": 7.2,
            "LLaVA-1.5-13B": 13.4, "LLaVA-NeXT-Vicuna-7B": 7.1, "LLaVA-NeXT-13B": 13.4, "LLaVA-NeXT-Mistral-7B": 7.6,
            "LLaVA-NeXT-8B": 8.0, "LLaVA-OneVision-0.5B": 1.0, "LLaVA-OneVision-0.5B-SI": 1.0, "LLaVA-OneVision": 8.0,
            "LLaVA-OneVision-SI": 8.0, "Granite-Vision-2B": 2.98, "SmolVLM-Instruct": 2.25}


def _dir_size(p):
    n = 0
    for root, _, files in os.walk(p):
        for f in files:
            try: n += os.path.getsize(os.path.join(root, f))
            except OSError: pass
    return n


def main():
    cfg, _, models, _ = setup(__doc__)
    hf = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    hub = os.path.join(hf, "hub")
    total, used, free = shutil.disk_usage(hf if os.path.exists(hf) else os.path.expanduser("~"))
    repos = [d for d in (os.listdir(hub) if os.path.isdir(hub) else []) if d.startswith("models--")]
    cached = {d.replace("models--", "").replace("--", "/").lower() for d in repos}
    need = sum(2.0 * PARAMS_B.get(m, 0.0) for m in models if cfg["models"][m].lower() not in cached)
    print(f"cache dir     : {hf}")
    print(f"disk free     : {free/2**30:8.1f} GB of {total/2**30:.0f} GB")
    print(f"models queued : {len(models)}   already cached: {sum(cfg['models'][m].lower() in cached for m in models)}")
    print(f"est. download : {need:8.1f} GB (bf16 weights; excludes benchmark images)")
    sizes = sorted(((_dir_size(os.path.join(hub, d)) / 2**30, d[len("models--"):].replace("--", "/")) for d in repos), reverse=True)
    for gb, name in sizes[:12]: print(f"   {gb:7.1f} GB  {name}")
    if free / 2**30 - need < 20:
        print("  *** less than 20 GB would be left: prune the cache or point HF_HOME at a larger volume ***")
    if not os.environ.get("HF_TOKEN"):
        try:
            from huggingface_hub import get_token
            if not get_token(): print("  no HF token: run `huggingface-cli login` if a download is refused")
        except Exception: pass


if __name__ == "__main__":
    main()
