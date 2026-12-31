import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch

from noise import input_digest, noise_grid, unit


def center(values):
    values = np.asarray(values, dtype=np.float64)
    residuals = values - values.mean(axis=1, keepdims=True)
    return residuals - residuals.mean(axis=(-2, -1), keepdims=True)


def fit_directions(pairs, grids, responses):
    pairs = np.asarray(pairs)
    n = len(pairs)
    if pairs.shape != (n, 2) or not n or np.any(pairs[:, 0] == pairs[:, 1]):
        raise ValueError("Provide an ordered pair of distinct nouns per training row.")
    if len({frozenset(row) for row in pairs}) != n:
        raise ValueError("Group all draws of an object pair into one row.")
    if grids.ndim != 5 or grids.shape[0] != n or grids.shape[1] < 2 or grids.shape[2:] != (16, 8, 8):
        raise ValueError("Expected noise grids of shape (pairs, draws, 16, 8, 8) with at least two draws.")
    if responses.shape != (*grids.shape[:2], 8, 8):
        raise ValueError("First-call response grids must match the training pairs and draws.")
    if not np.isfinite(grids).all() or not np.isfinite(responses).all():
        raise ValueError("Nonfinite training inputs.")
    x = center(grids).transpose(0, 1, 3, 4, 2).reshape(n, -1, 16)
    y = center(responses).reshape(n, -1)
    slopes = np.stack([np.linalg.lstsq(a, b, rcond=None)[0] for a, b in zip(x, y)])
    nouns = np.unique(pairs)
    contrast = (pairs[:, 0, None] == nouns).astype(float) - (pairs[:, 1, None] == nouns)
    design = np.column_stack((np.ones(n), contrast))
    penalty = np.eye(len(nouns) + 1)[1:]
    system = np.vstack((design, penalty))
    targets = np.vstack((slopes, np.zeros((len(nouns), 16))))
    weights = np.linalg.lstsq(system, targets, rcond=None)[0][1:]
    return nouns, weights


def read_direction(path, model, target, reference):
    with np.load(path, allow_pickle=False) as saved:
        if saved["model"].item() != model:
            raise ValueError("Fit the dictionary with the model used in this run.")
        vectors = dict(zip(saved["nouns"].tolist(), saved["weights"], strict=True))
        if any({target, reference} == set(p) for p in saved["pairs"]):
            raise ValueError("This object pair was used for fitting.")
    if target not in vectors or reference not in vectors:
        raise ValueError("Both nouns must occur in the training vocabulary.")
    return unit(vectors[target] - vectors[reference])


def train(runs, output):
    grouped = defaultdict(dict)
    models = set()
    for folder in runs:
        spec = json.loads((folder / "input.json").read_text())
        request = spec["request"]
        if spec["arm"] != "native" or request["wording"] != "base":
            raise ValueError("Fit on original, unedited requests only.")
        models.add(spec["model"])
        key = (request["target"], request["reference"])
        seed = spec["seed"]
        if seed in grouped[key]:
            raise ValueError("Duplicate seed for a training pair.")
        latent = torch.from_numpy(np.load(folder / "latent.npy", allow_pickle=False))
        if input_digest(latent) != spec["input_sha256"]:
            raise ValueError(f"Unexpected model input in {folder}")
        with np.load(folder / "trace.npz", allow_pickle=False) as trace:
            first = trace["grid"][0]
        grouped[key][seed] = (noise_grid(latent, request["direction"]), first)
    if len(models) != 1 or len({len(seeds) for seeds in grouped.values()}) != 1:
        raise ValueError("Use one model and the same number of draws per training pair.")
    pairs = list(grouped)
    grids = np.stack([[x for x, _ in draws.values()] for draws in grouped.values()])
    responses = np.stack([[y for _, y in draws.values()] for draws in grouped.values()])
    nouns, weights = fit_directions(pairs, grids, responses)
    with output.open("xb") as stream:
        np.savez_compressed(stream, model=models.pop(), pairs=pairs, nouns=nouns, weights=weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit noun directions on first-call grids from native runs.")
    parser.add_argument("runs", nargs="+", type=Path, help="Run directories containing latent and trace arrays")
    parser.add_argument("--output", type=Path, required=True, help="New dictionary file")
    args = parser.parse_args()
    train(args.runs, args.output)
