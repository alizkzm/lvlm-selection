"""GPU pass 2: hidden states for the representation baselines (RankMe, nuclear/Frobenius ratio, MIR)."""
from _setup import setup
from orbit.representations import run_representations

if __name__ == "__main__":
    cfg, _, models, benches = setup(__doc__)
    run_representations(cfg, models, benches)
