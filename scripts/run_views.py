"""GPU pass 1: answer-letter distributions of every item and of its versions, for every model and skill."""
from _setup import setup
from orbit.views import run_views

if __name__ == "__main__":
    cfg, _, models, benches = setup(__doc__)
    run_views(cfg, models, benches)
