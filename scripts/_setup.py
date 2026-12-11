"""Shared start of every script: parse --config and the model/benchmark subsets, load the ground truth, set paths."""
import argparse, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from orbit import data, model, versions
from orbit.common import load_config, set_determinism


def setup(doc, subsets=True):
    ap = argparse.ArgumentParser(description=doc)
    ap.add_argument("--config", default="configs/orbit.yaml")
    if subsets:
        ap.add_argument("--models", nargs="+", help="subset of the models in the config")
        ap.add_argument("--benchmarks", nargs="+", help="subset of the benchmarks in the config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    set_determinism(cfg["seed"])
    data.IMAGE_DIR = cfg["image_dir"]
    model.MAX_IMAGE_PX = cfg["max_image_px"]
    versions.PERM_MAX_K = cfg["perm_max_k"]
    gt = data.load_gt(cfg["gt_selected"], cfg["gt_full"], cfg["gt_alias"])
    models = (a.models if subsets and a.models else list(cfg["models"]))
    benches = (a.benchmarks if subsets and a.benchmarks else list(cfg["benchmarks"]))
    return cfg, gt, models, benches
