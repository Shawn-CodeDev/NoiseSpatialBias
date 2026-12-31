import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.stats import binomtest, ttest_1samp

from noise import DIRECTIONS, FIXED


SIGN = {"base": 1, "direction": -1, "order": -1, "inverse": 1}


def margin(detections, original):
    boxes = []
    for key in ("target", "reference"):
        candidates = [box for box in detections.get(original[key], []) if box[4] > 0.3]
        if not candidates:
            return 0.0
        boxes.append(max(candidates, key=lambda box: box[4])[:4])
    corners = np.asarray(boxes, dtype=float).reshape(2, 2, 2)
    if not np.isfinite(corners).all() or (corners[:, 1] < corners[:, 0]).any():
        raise ValueError("Invalid detection coordinates.")
    target, reference = corners.mean(axis=1)
    offset = target - reference
    distance = np.linalg.norm(offset)
    if distance == 0:
        return 0.0
    axis = np.asarray(DIRECTIONS[original["direction"]])
    signed = offset @ axis
    width = (corners[:, 1] - corners[:, 0]).sum(0) @ abs(axis)
    return float(np.sign(signed) * max(0.0, abs(signed) - 0.1 * width) / distance)


def response(folder, spec, metric):
    request = spec["request"]
    sign = SIGN[request["wording"]]
    if metric == "score":
        with np.load(folder / "trace.npz", allow_pickle=False) as trace:
            score = trace["score"].astype(float)
        if score.shape != (spec["steps"],) or not np.isfinite(score).all():
            raise ValueError(f"Invalid trace in {folder}")
        return score * sign
    detail = json.loads((folder / "eval_geneval.json").read_text())["official_detail"]
    if detail["prompt"] != request["prompt"]:
        raise ValueError(f"Detection prompt mismatch in {folder}")
    g = margin(json.loads(detail["details"]), spec["original"])
    success = sign * g > 0.5
    if success != bool(detail["correct"]):
        raise ValueError(f"Detector label mismatch in {folder}")
    return float(success) if metric == "success" else g


def fixed_effects(values):
    pp, pm, mp, mm = (np.asarray(values[key], dtype=float) for key in FIXED)
    return {
        "noun": (pp - mp + pm - mm) / 2,
        "control": (pp - pm + mp - mm) / 2,
        "difference": pm - mp,
    }


def reflection_effects(values, coefficients):
    p, r = coefficients
    noun = np.sign(p) * (values["native"] - values["noun"])
    control = np.sign(r) * (values["native"] - values["ortho"])
    return {
        "noun": noun,
        "control": control,
        "difference": noun - control,
        "absolute_difference": abs(noun) - abs(control),
        "negative_only": (values["noun"] - values["native"]) * (p < 0),
    }


def wording_effects(values):
    base, direction, order, inverse = (values[word] for word in SIGN)
    return {
        "shared": (base + direction + order + inverse) / 4,
        "noun_order": (base + direction - order - inverse) / 4,
        "direction_word": (base - direction + order - inverse) / 4,
        "request": (base - direction - order + inverse) / 4,
    }


def paired_effects(records, experiment):
    words = list(dict.fromkeys(word for word, arm in records))
    if experiment in ("wordings", "reversal"):
        required = tuple(SIGN) if experiment == "wordings" else ("base", "direction")
        if set(words) != set(required):
            raise ValueError(f"Expected wordings {required}")
        words = required
    elif len(words) != 1:
        raise ValueError("Use a single wording for this comparison.")
    arms = {
        "fixed": tuple(FIXED),
        "reversal": tuple(FIXED),
        "reflection": ("native", "noun", "ortho"),
        "exchange": ("AA", "BB", "BA", "AB", "C"),
        "wordings": ("AA", "BA", "C"),
    }[experiment]
    if set(records) != {(word, arm) for word in words for arm in arms}:
        raise ValueError(f"Expected exactly {arms} for each wording.")
    for arm in arms:
        if len({records[word, arm][0]["input_sha256"] for word in words}) != 1:
            raise ValueError("The same arm must reuse its input under all wordings.")
    values = {word: {arm: records[word, arm][1] for arm in arms} for word in words}
    v = values[words[0]]
    if experiment == "fixed":
        return fixed_effects(v)
    if experiment == "reversal":
        original = fixed_effects(v)
        reverse = fixed_effects(values["direction"])
        return {**{f"original_{k}": x for k, x in original.items()},
                **{f"reverse_{k}": x for k, x in reverse.items()},
                "common_noun": (original["noun"] + reverse["noun"]) / 2,
                "modulation": (original["noun"] - reverse["noun"]) / 2}
    if experiment == "reflection":
        p = records[words[0], "noun"][0]["initial_coefficients"]
        r = records[words[0], "ortho"][0]["initial_coefficients"]
        if not np.allclose(p, r, rtol=0, atol=1e-10):
            raise ValueError("Reflections must share their original projections.")
        return reflection_effects(v, p)
    if experiment == "wordings":
        effects = {}
        for arm in ("BA", "C"):
            changes = {word: block[arm] - block["AA"] for word, block in values.items()}
            effects.update({f"{arm}_{k}": x for k, x in wording_effects(changes).items()})
        return effects
    aa, bb, ba, ab, checker = (v[arm] for arm in arms)
    mean_change, control_change = abs(ba - aa), abs(checker - aa)
    return {"mean_change": mean_change, "checker_change": control_change,
            "absolute_difference": mean_change - control_change,
            "patch_energy": ((aa + ab - ba - bb) / 2) ** 2,
            "residual_energy": ((aa + ba - ab - bb) / 2) ** 2,
            "interaction_energy": ((aa + bb - ba - ab) / 2) ** 2}


def analyze(folders, experiment, metric, seed):
    grouped = defaultdict(dict)
    conditions = set()
    for folder in folders:
        spec = json.loads((folder / "input.json").read_text())
        req = spec["request"]
        conditions.add((spec["model"], spec["steps"], spec.get("dose")))
        key = req["pair_id"], spec["seed"], spec.get("donor_seed")
        cell = req["wording"], spec["arm"]
        if cell in grouped[key]:
            raise ValueError(f"Duplicate cell {key} {cell}.")
        grouped[key][cell] = spec, response(folder, spec, metric)
    if len(conditions) != 1:
        raise ValueError("Compare one model, schedule and dose at a time.")
    per_pair = defaultdict(list)
    for (pair, _, _), rows in grouped.items():
        per_pair[pair].append(paired_effects(rows, experiment))
    n = len(per_pair)
    if n < 2:
        raise ValueError("At least two different object pairs are needed for a paired interval.")
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), 10000) / n
    report = {}
    for key in next(iter(per_pair.values()))[0]:
        values = np.array([np.mean([row[key] for row in group], axis=0) for group in per_pair.values()])
        lo, hi = np.quantile(weights @ values, [.025, .975], axis=0)
        stats = {"mean": values.mean(axis=0).tolist(), "lo": lo.tolist(), "hi": hi.tolist()}
        if values.ndim == 1:
            stats["p_unadjusted"] = float(ttest_1samp(values, 0).pvalue) if np.ptp(values) > 0 else None
            if key == "negative_only" and metric == "success" and n == len(grouped):
                wins, losses = int((values > 0).sum()), int((values < 0).sum())
                p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
                stats.update(wins=wins, losses=losses, p_exact=p)
        report[key] = stats
    return {"experiment": experiment, "metric": metric, "pairs": n, "effects": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute paired effects and whole-pair bootstrap intervals.")
    parser.add_argument("experiment", choices=("fixed", "reversal", "reflection", "exchange", "wordings"))
    parser.add_argument("runs", nargs="+", type=Path, help="Matched run directories, one per arm and wording")
    parser.add_argument("--metric", choices=("score", "margin", "success"), default="score",
                        help="Use trace.npz for score or supply eval_geneval.json per run for final outcomes")
    parser.add_argument("--bootstrap-seed", type=int, default=789343)
    args = parser.parse_args()
    print(json.dumps(analyze(args.runs, args.experiment, args.metric, args.bootstrap_seed),
                     indent=2, allow_nan=False))
