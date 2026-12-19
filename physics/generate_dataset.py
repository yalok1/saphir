import argparse
import json
from pathlib import Path
import torch
from .simulator import initial_fields, simulate

SIZES = dict(train=2000, validation=200, test_id=200, test_ood=200, demo=20)


def batches(root, split, batch_size=20):
    record = torch.load(Path(root) / (split + ".pt"), map_location="cpu", weights_only=True)
    for x in record["initial"].split(batch_size):
        yield simulate(x, record["frames"], record["r"])


def generate_dataset(root="data", size=64, r=0.15, seed=42, export=False):
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    if not 0 < r <= .25 or size < 8:
        raise ValueError("Invalid r or size")
    config = dict(size=size, frames=52, r=r, domain=[-1, 1], boundary="periodic",
                  normalization="(T_K-300)/100", splits={})
    for i, (name, n) in enumerate(SIZES.items()):
        x = initial_fields(n, seed+i, size, name == "test_ood")
        config["splits"][name] = dict(seed=seed+i, count=n)
        torch.save(dict(initial=x, r=r, frames=52, seed=seed+i), root / (name+".pt"))
        if export or name == "demo":
            folder = root / (name+"_frames")
            folder.mkdir(exist_ok=True)
            for j, batch in enumerate(batches(root, name)):
                torch.save(batch, folder / f"{j:03}.pt")
    (root/"manifest.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data")
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--r", type=float, default=.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--export", action="store_true")
    torch.set_num_threads(2)
    generate_dataset(**vars(p.parse_args()))
