import argparse
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_ENABLE_PARALLEL_LOADING"] = "false"

import numpy as np
import torch

from fit import read_direction
from noise import FIXED, basis, exchange, gaussian, input_digest, intervene, projections, seed_for


WORDS = ("base", "direction", "order", "inverse")
SWAPS = ("AA", "BB", "BA", "AB", "C")


def requests(path, pair_id):
    selected = {}
    with path.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            if row["pair_id"] != pair_id:
                continue
            name = row["wording"]
            if name in selected:
                raise ValueError(f"Duplicate wording {name} for {pair_id}")
            selected[name] = row
    if "base" not in selected:
        raise ValueError(f"Missing base request for {pair_id}")
    return selected


def prepare(args):
    rows = requests(args.prompts, args.pair_id)
    if args.wording not in rows:
        raise ValueError(f"Available wordings for {args.pair_id}: {', '.join(rows)}")
    original = rows["base"]
    z = gaussian(args.seed)
    spec = {
        "model": args.model,
        "seed": args.seed,
        "steps": args.steps,
        "arm": args.arm,
        "request": rows[args.wording],
        "original": original,
    }
    if args.arm in SWAPS:
        if args.donor_seed is None or args.donor_seed == args.seed:
            raise ValueError("Exchange requires a distinct --donor-seed.")
        spec["donor_seed"] = args.donor_seed
        z = exchange(z, gaussian(args.donor_seed))[args.arm]
    elif args.arm != "native" or args.dictionary is not None:
        if args.dictionary is None:
            raise ValueError("Supply a fitted --dictionary for fixed doses or reflections.")
        noun = read_direction(args.dictionary, args.model, original["target"], original["reference"])
        control_seed = seed_for("axis-orthogonal-v1", args.pair_id)
        axes = basis(noun, original["direction"], control_seed)
        spec["control_seed"] = control_seed
        spec["initial_coefficients"] = projections(z, axes).tolist()
        if args.arm in FIXED:
            spec["dose"] = args.dose
        if args.arm != "native":
            z = intervene(z, axes, args.arm, args.dose)
        spec["actual_coefficients"] = projections(z, axes).tolist()
    spec["input_sha256"] = input_digest(z)
    return spec, z


def main():
    parser = argparse.ArgumentParser(
        description="Construct an experimental noise input. Supply a local checkpoint to run inference.",
        epilog="Use NumPy and PyTorch for input construction. CUDA inference also uses Diffusers, "
               "Transformers, Accelerate, SentencePiece and Safetensors."
    )
    parser.add_argument("--prompts", type=Path, default=Path(__file__).with_name("prompts.jsonl"))
    parser.add_argument("--pair-id", required=True)
    parser.add_argument("--wording", choices=WORDS, default="base")
    parser.add_argument("--model", choices=("sd35m", "fluxdev"), default="sd35m")
    parser.add_argument("--steps", type=int, choices=(14, 28), default=28)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--donor-seed", type=int, help="Second seed for patch exchanges")
    parser.add_argument("--arm", choices=("native", *SWAPS, *FIXED, "noun", "ortho"), default="native",
                        help="AA/BB draw, BA/AB patch exchange, C checkerboard, pp/pm/mp/mm fixed signs, "
                             "noun/ortho reflection")
    parser.add_argument("--dictionary", type=Path, help="Model-specific noun weights from fit.py")
    parser.add_argument("--dose", type=float, default=2.0, help="Absolute target for both fixed coordinates")
    parser.add_argument("--model-dir", type=Path, help="Local Diffusers checkpoint for optional CUDA sampling")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory.")
    if args.model_dir and not (args.model_dir / "model_index.json").is_file():
        parser.error("Provide a local checkpoint containing model_index.json.")
    if args.donor_seed is not None and args.arm not in SWAPS:
        parser.error("--donor-seed is only used for exchange experiments.")
    if args.dictionary and args.arm in SWAPS:
        parser.error("Patch exchanges use the two seed draws directly.")
    torch.set_num_threads(1)
    try:
        spec, latent = prepare(args)
    except ValueError as error:
        parser.error(str(error))
    args.output.mkdir(parents=True)
    np.save(args.output / "latent.npy", latent.float().numpy(), allow_pickle=False)
    (args.output / "input.json").write_text(json.dumps(spec, indent=2) + "\n")
    if args.model_dir:
        from sampling import generate
        generate(args.model_dir.resolve(), spec, latent, args.output)


if __name__ == "__main__":
    main()
