"""CPU: Orbit, its aligned-entropy diagnosis and every baseline per (model, skill), from the two passes, as one CSV."""
import os

from _setup import setup
from orbit.scores import load_representations, load_views, skill_table
from orbit.views import run_signature

if __name__ == "__main__":
    cfg, gt, models, benches = setup(__doc__)
    cells = {k: v for k, v in load_views(cfg["views_out"], run_signature(cfg)).items() if k[1] in benches}
    reps = load_representations(cfg["representations_out"])
    df = skill_table(cells, gt, models, reps)
    os.makedirs(os.path.dirname(cfg["scores_out"]) or ".", exist_ok=True)
    df.to_csv(cfg["scores_out"], index=False, lineterminator="\n")
    print(f"{len(df)} (model, skill) rows over {df.groupby(['benchmark', 'skill']).ngroups} skills -> {cfg['scores_out']}")
