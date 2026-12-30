"""Generate all 30 original ReWeave settings. Keep completed outputs for evaluation."""

from panel import cells, folder
from run_reweave import generate
from threadpoolctl import threadpool_limits
from pathlib import Path

if __name__ == "__main__":
    with threadpool_limits(limits=1):
        for c in cells:
            path = Path("generated") / (folder(c).name + ".npz")
            if not path.exists():
                print("Generating", c, flush=True)
                generate(c, 0, path)
