import argparse
import csv
import gzip
import json
import os
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.stats import binomtest, t, ttest_1samp

from fit import fit_directions
from noise import DIRECTIONS


NAMES = tuple(DIRECTIONS)
AXES = np.asarray(list(DIRECTIONS.values()))


def measurements(boxes, dirs):
    center = boxes.mean(-2)
    diff = center[..., 0, :] - center[..., 1, :]
    size = np.diff(boxes, axis=-2).sum(axis=(-2, -3))
    axis = AXES[dirs].reshape((len(dirs), ) + (1, ) * (diff.ndim - 2) + (2, ))
    length = np.linalg.norm(diff, axis=-1)
    signed = (diff * axis).sum(-1)
    norm = (size * abs(axis)).sum(-1)

    def fraction(x):
        return np.divide(x, length, out=np.zeros_like(x), where=length > 0)

    g = fraction(np.sign(signed) * np.maximum(abs(signed) - .1 * norm, 0))
    return SimpleNamespace(
        g=g,
        visible=np.isfinite(length),
        angle=fraction(signed),
        px=np.nan_to_num(signed),
        centers=center,
        offset=diff
    )


def load(directory):
    def arrays(name):
        with np.load(directory / (name + ".npz"), allow_pickle=False) as f:
            return dict(f)


    pool = json.loads((directory / "panel1024.json").read_text())
    assert len(pool) == 1024 and all(e["id"] == f"sp{i:03d}" for i, e in enumerate(pool))
    names = np.array([[e["position"][k] for k in ("target", "reference")] for e in pool])
    assert len({tuple(sorted(row)) for row in names}) == 1024
    dirs = np.array([NAMES.index(e["position"]["direction"]) for e in pool])
    assert (dirs == np.arange(1024) % 4).all()
    shapes = dict(
        sd35m=(256, 4),
        fluxdev=(256, 4),
        short=(128, 4),
        inverse=(128, 4),
        wideflux=(768, 4),
        swap=(64, 3),
        wordings=(64, 3, 3),
        axis=(64, 4),
        replica=(256, 4),
        cross=(256, 4),
        reflect=(256, 3),
        repeat_sd35m=(32, 2, 2, 2),
        repeat_fluxdev=(32, 2, 2, 2)
    )
    obs = {}
    for k, shape in shapes.items():
        start = 0 if k in ("sd35m", "fluxdev", "inverse",
                           "short") else (128 if k in ("axis", "swap", "wordings") else 256)
        obs[k] = SimpleNamespace(
            start=start,
            boxes=np.full((*shape, 2, 2, 2), np.nan),
            trace=np.zeros((*shape, 14 if k == "short" else 28)),
            dirs=dirs[start:start + shape[0]],
            y=np.full(shape, -1),
            sign=np.zeros(shape),
            gpu=np.full(shape, "", dtype="U40")
        )
    inputs = {
        s: arrays(s + "_inputs")
        for s in ("axis", "replica", "reflect", "repeat_sd35m", "repeat_fluxdev")
    }
    sw = {(r["id"], r["arm"]): r for r in csv.DictReader((directory / "input.csv").read_text().splitlines())}
    seen = set()
    with gzip.open(directory / "records.jsonl.gz", "rt") as f:
        for line in f:
            v = json.loads(line)
            k = v["group"]
            ix = tuple(v["index"])
            o = obs[k]
            i = o.start + ix[0]
            e = pool[i]
            row = v["record"]
            uid = e["id"]
            assert v["id"] == uid == row["prompt_id"] and o.y[ix] == -1
            detail = row["official_detail"]
            meta = json.loads(detail["metadata"])
            assert detail["prompt"] == meta["prompt"]
            boxes = json.loads(detail["details"])
            for rows in boxes.values():
                assert rows[0][4] == max(a[4] for a in rows) and min(a[4] for a in rows) > .3
            for j, name in enumerate(names[i]):
                if name in boxes:
                    o.boxes[ix + (j, )] = np.array(boxes[name][0][:4], float).reshape(2, 2)
            b, a = meta["include"]
            noun_order = int(k == "inverse" or (k == "wordings" and ix[1] > 0))
            reverse = (
                k == "cross" or (k == "wordings" and ix[1] < 2)
                or (k.startswith("repeat") and ix[2] == 1)
            )
            assert [a["class"], b["class"]] == list(names[i, ::(-1 if noun_order else 1)])
            assert a["position"] == [NAMES[dirs[i] ^ noun_order ^ int(reverse)], 0]
            o.sign[ix] = -1 if reverse else 1
            assert row["correct"] == row["U"] == detail["correct"] == row["y_dep"]["include_1_position"]
            o.y[ix] = row["correct"]
            o.gpu[ix] = v["gpu"] or ""
            x = np.asarray(v["trace"])
            if x.ndim == 2:
                x = x[:, 8]
            o.trace[ix] = x
            if k in ("swap", "wordings"):
                assert v["seed"] == e["seeds"][:2] and v["sha"] == sw[uid, v["arm"]]["sha256"]
            elif k in inputs or k == "cross":
                spec = inputs["replica" if k == "cross" else k]
                aidx = (ix[0], ix[1], 2 * ix[3] + (ix[0] // 4) % 2) if k.startswith("repeat") else ix
                assert v["seed"] == spec["seed"][aidx[:-1]] and v["sha"] == spec["sha"][aidx]
            else:
                assert v["seed"] == e["seeds"][ix[1]]
            path = detail["filename"]
            assert path not in seen
            seen.add(path)

    for k, o in obs.items():
        assert np.all(o.y >= 0) and np.isfinite(o.trace).all()
        o.__dict__.update(vars(measurements(o.boxes, o.dirs)))
        np.testing.assert_array_equal(o.y, o.g * o.sign > .5, err_msg=k)
        o.y = o.y.astype(float)
    for k in ("axis", "replica", "repeat_sd35m", "repeat_fluxdev"):
        assert np.unique(inputs[k]["sha"]).size == inputs[k]["sha"].size
    for k in ("replica", "reflect"):
        np.testing.assert_array_equal(inputs[k]["seed"], inputs["replica"]["seed"])
    np.testing.assert_array_equal(inputs["repeat_sd35m"]["seed"], inputs["repeat_fluxdev"]["seed"])
    seeds = [s for e in pool for s in e["seeds"]]
    for k in ("axis", "replica", "repeat_sd35m"):
        seeds.extend(inputs[k]["seed"].ravel().tolist())
    assert len(set(s % (2**32) for s in seeds)) == len(seeds)
    d = SimpleNamespace(**obs, dirs=dirs, inputs=inputs, sw=sw)
    training = arrays("training_maps")
    train = training["train"]
    hold = np.arange(128, 192)
    np.testing.assert_array_equal(train, np.r_[0:128, 192:256])
    noise = arrays("local")
    x = noise["x"].astype(float)
    for model in ("sd35m", "fluxdev"):
        vocab, weights = fit_directions(names[train], x[train], training[model])
        design = (names[:, 0, None] == vocab).astype(float) - (names[:, 1, None] == vocab)
        vectors = design @ weights
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        if model == "sd35m":
            d.v = vectors[hold]
        else:
            d.fluxcoef = (noise["flux_moments"] * vectors[256:, None, :]).sum(-1)
    d.moment = (x[hold] * (np.arange(8) - 3.5)).mean((-2, -1))
    d.coef = np.einsum("ijk,ik->ij", d.moment, d.v)
    return d


@lru_cache(maxsize=5)
def boot(n, seed):
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), 10000) / n


def ci(x, seed=789343, keep=None):
    x = np.asarray(x, float)
    w = boot(len(x), seed)
    if keep is not None:
        w = w[:, keep]
        w = w / w.sum(1, keepdims=True)
        x = x[keep]
    return [x.mean(), *np.quantile(w @ x, [.025, .975])]


def holm(p):
    p = np.asarray(p)
    ix = p.argsort()
    return np.minimum(1, np.maximum.accumulate(p[ix] * np.arange(len(p), 0, -1)))[ix.argsort()]


def pval(x):
    return float(ttest_1samp(x, 0).pvalue)


def fx(x):
    x = x.astype(float)
    p = (x[:, 0] - x[:, 2] + x[:, 1] - x[:, 3]) / 2
    q = (x[:, 0] - x[:, 1] + x[:, 2] - x[:, 3]) / 2
    return np.stack([p, q, x[:, 1] - x[:, 2]])


def centered(x):
    return x - x.mean(axis=1, keepdims=True)


def pooled(x, y, seed):
    a, b = centered(x), centered(y)
    w = np.vstack([np.ones(len(a)), boot(len(a), seed)])
    corr = (w @ (a * b).sum(1)) / np.sqrt((w @ (a * a).sum(1)) * (w @ (b * b).sum(1)))
    return [corr[0], *np.quantile(corr[1:], [.025, .975])]


def endpoints(d, tables, extra):
    orig = d.sd35m
    extra["SD_categories"] = np.bincount(
        np.select([~orig.visible, orig.px < 0, orig.px == 0, orig.angle <= .5, orig.g <= .5],
                  np.arange(5), 5).ravel()
    )

    def unit(z):
        n = np.linalg.norm(z, axis=-1, keepdims=True)
        return z / np.where(n > 0, n, np.nan)

    tables["match"] = []
    for other in (d.inverse, d.short):
        s, b = [], []
        for x, y in zip(unit(orig.offset[:128]), unit(other.offset)):
            keep = np.isfinite(x + y).all(1)
            if keep.sum() < 2:
                continue
            z = x[keep] @ y[keep].T
            for r, v in [(z, s), (2 * z * z - 1, b)]:
                v.append([np.diag(r).mean(), r[~np.eye(len(r), dtype=bool)].mean()])
        a, c = np.array(s).T
        interval = np.quantile(
            np.random.default_rng(27514).choice(a - c, (10000, len(s))).mean(1), [.025, .975]
        )
        tables["match"].append([len(s), a.mean(), c.mean(), (a - c).mean(), *interval])
        extra.setdefault("axis_without_sign", []).append(np.mean(np.subtract(*np.array(b).T)))

    ix = slice(128, 192)

    def arms(field):
        return np.concatenate((getattr(orig, field)[ix, :2], getattr(d.swap, field)), axis=1)

    g, y, s, px = map(arms, ["g", "y", "trace", "px"])
    wseed = 847102

    def ab(z):
        return abs(z[:, 2] - z[:, 0]), abs(z[:, 4] - z[:, 0])

    def difference(a, b):
        return [a.mean(), b.mean(), *ci(a - b, wseed)]

    tbl = [[
        np.mean([float(d.sw[f"sp{i}", arm]["distance_A"]) for i in range(128, 192)])
        for arm in ["BA", "C"]
    ]]
    tests = []
    for z in (s[..., 0], s[..., 6], g, y * 100):
        a, b = ab(z)
        tests.append(pval(a - b))
        tbl.append(difference(a, b))
    tables["coarse"] = tbl
    both = arms("visible")[:, [0, 2, 4]].all(1)
    extra["continuous"] = [both.sum(), *ci(np.subtract(*ab(px)), wseed, both)]
    donor = []
    for z in (s[..., 6], g):
        a, b, ba, ab1 = z.T[:4]
        squares = np.stack([a + ab1 - ba - b, a + ba - ab1 - b, a + b - ba - ab1])**2 / 4
        tests.append(pval(squares[0] - squares[1]))
        donor.append(list(100 * squares.sum(1) / squares.sum()))

    def grid(field):
        return np.concatenate((arms(field)[:, None, [0, 2, 4]], getattr(d.wordings, field)), 1)

    G, Y, X, V, A = map(grid, ["g", "y", "px", "visible", "angle"])
    T = grid("trace") * np.array([1, -1, -1, 1])[None, :, None, None]
    tables["equiv"] = []
    for z in (T[..., 6], G, Y * 100):
        a, b = z[:, [0, 3], 1].T - z[:, [0, 3], 0].T
        c, e = z[:, [0, 3], 2].T - z[:, [0, 3], 0].T
        tests.extend([pval(a * b - c * e), pval(abs(a - b) - abs(c - e))])
        tables["equiv"].append(difference(abs(a - b), abs(c - e)))
    p = holm(tests)
    tables["donor"] = [u + [v] for u, v in zip(donor, p[4:6])]
    tables["bothforms"] = []
    for j in (0, 3):
        for k in (1, 2):
            delta = Y[:, j, k] - Y[:, j, 0]
            tables["bothforms"].append([(delta > 0).sum(), (delta < 0).sum(), (delta != 0).sum(),
                                        (delta == 0).sum()])
    design = np.array([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]])

    def components(z, j=1):
        return (z[:, :, j] - z[:, :, 0]) @ design / 4

    def share(z):
        q = (components(z)**2).sum(0)
        return 100 * q / q.sum()

    vis = V[:, :, :2].all((1, 2))
    tables["jointword"] = [share(z) for z in (T[..., 0], T[..., 6], T[..., 27], G, G[vis], X[vis])]
    l, c, st, sv = map(lambda z: components(z)**2, (G, G[:, :, [0, 2]], T[..., 0], T[..., 6]))
    raw = G[:, :, 0] @ design / 4

    def jack(a, b):

        def ratio(x):
            return x[..., 0] / x.sum(-1)

        v = ratio(a.sum(0)) - ratio(b.sum(0))
        se = (ratio(a.sum(0) - a) - ratio(b.sum(0) - b)).std() * np.sqrt(len(a) - 1)
        return 2 * t.sf(abs(v) / se, len(a) - 1)

    p = [
        pval(z) for z in [
            raw[:, 3], raw[:, 1]**2 - raw[:, 2]**2, l[:, 0] - l[:, 1], l[:, 1] - l[:, 2], l[:, 0] -
            l[:, 3], (l - c).sum(1)
        ]
    ]
    p.extend([jack(st, sv), jack(sv, l)])
    for z in (d.axis.trace[..., 0], d.axis.trace[..., 6], d.axis.g, d.axis.y):
        p.extend([pval(fx(z)[i]) for i in (0, 2)])
    extra["shared_vs_request_holm16"] = holm(p)[4]
    a, b = X[:, [0, 3], 0], X[:, [1, 2], 0]
    mask = V[:, [0, 3], 0] & V[:, [1, 2], 0]
    goal = mask & (a > 0) & (b < 0)
    angle = (A[:, [0, 3], 0] > .5) & (A[:, [1, 2], 0] < -.5)
    extra["opposite_requests"] = [
        mask.sum(), (a * b > 0).sum(), (a * b < 0).sum(), (mask & (a * b == 0)).sum(),
        goal.sum(), (goal & ~angle).sum(), (goal & angle).sum(),
        (Y[:, [0, 3], 0] * Y[:, [1, 2], 0]).sum()
    ]
    d.beta = [components(v) for v in (T[..., 0], T[..., 6], T[..., 27], G)]


def predictions(d, tables, extra):
    ix = slice(128, 192)
    a = d.sd35m
    targets = [a.trace[ix, :, j] for j in (0, 6, 27)] + [a.g[ix], a.y[ix]]
    observed = np.array([pooled(d.coef, t, 673408) for t in targets])

    def normalize(x):
        y = (x - x.mean(-1, keepdims=True)).reshape(-1, 256)
        return y / np.linalg.norm(y, axis=1, keepdims=True)

    outcomes = normalize(np.stack(targets)).T
    rng = np.random.default_rng(14235)
    counts = np.zeros((5, 2))
    for _ in range(100):
        order = np.empty((100, 64), int)
        for j in range(4):
            ids = np.flatnonzero(d.dirs[ix] == j)
            order[:, ids] = ids[rng.random((100, len(ids))).argsort(axis=1)]
        r = rng.normal(size=(100, 64, 16))
        r -= (r * d.v).sum(-1, keepdims=True) * d.v
        for k, v in enumerate((d.v[order], r / np.linalg.norm(r, axis=-1, keepdims=True))):
            x = np.einsum("nsc,rnc->rns", d.moment, v)
            counts[:, k] += (abs(normalize(x) @ outcomes) >= abs(observed[:, 0])).sum(0)
    pv = (counts + 1) / 10001
    extra["table5_holm10_sensitivity"] = holm(pv.ravel()).reshape(5, 2)
    tables["corr"] = np.column_stack([observed, pv])
    dc = d.coef[:, 1] - d.coef[:, 0]
    w = np.vstack((np.full((1, 64), 1 / 64), boot(64, 1830)))

    def corr(x, y):
        u, v = w @ x, w @ y
        return (w @ (x * y) - u * v) / np.sqrt((w @ (x * x) - u * u) * (w @ (y * y) - v * v))

    tables["predictswap"] = []
    for j, x in enumerate(d.beta):
        b, c = corr(dc, x[:, 0]), corr(dc, x[:, 3])
        tables["predictswap"].append([
            v for z in [b, c, b - c] for v in [z[0], *np.quantile(z[1:], [.025, .975])]
        ])
        if j == 0:
            extra["bridge_bonferroni"] = np.quantile((b - c)[1:], [.00625, .99375])
            rng = np.random.default_rng(1831)
            idx = np.empty((10000, 64), int)
            for i in range(4):
                who = np.flatnonzero(d.dirs[ix] == i)
                idx[:, who] = who[rng.random((10000, 16)).argsort(axis=1)]
            null = np.einsum("nc,rnc->rn", d.moment[:, 1] - d.moment[:, 0], d.v[idx])
            z = centered(null)
            z = z / np.linalg.norm(z, axis=1, keepdims=True)
            t = x[:, 0] - x[:, 0].mean()
            extra["bridge_perm"] = (1 + np.sum(abs(z @ (t / np.linalg.norm(t))) >= abs(b[0]))) / 10001
    extra["flux_natural"] = [
        pooled(d.fluxcoef, y, 29533) for y in (d.wideflux.trace[:, :, 0], d.wideflux.g, d.wideflux.y)
    ]


def fixed(d, tables, extra):
    main, rev, ref = d.replica, d.cross, d.reflect
    coeff = d.inputs["reflect"]["coef"]

    def reflection(z):
        p, r = ((z[:, [0]] - z[:, 1:]) * np.sign(coeff[:, 0])).T
        return np.stack([p, r, p - r])

    G, Y = fx(main.g), fx(main.y * 100)
    B, C = fx(rev.g), fx(rev.y * 100)
    L, M = reflection(ref.g), reflection(ref.y * 100)

    def tests(*groups):
        return holm([pval(z[i]) for z in groups for i in [0, 2]])

    p = tests(G, Y)
    r = tests(B)
    q = holm([pval(v) for z in (L, M) for v in (z[0], z[2], abs(z[0]) - abs(z[1]))])

    def row(z, pv=()):
        return [x for col in z for x in ci(col)] + list(pv)

    tables["effect"] = [
        row(G, p[:2]),
        row(B, r),
        row(Y, p[2:]),
        row(C),
        row(fx(100 * (main.g < -.5))),
        row(fx(100 * (abs(main.g) > .5))),
        row(L, q[:2]),
        row(M, q[3:5])
    ]
    tables["absreflect"] = [[abs(z[0]).mean(),
                             abs(z[1]).mean(), *ci(abs(z[0]) - abs(z[1])), test]
                            for z, test in ((L, q[2]), (M, q[5]))]
    extra["P_joint_sign"] = [((G[0] > 0) & (B[0] > 0)).sum(), ((G[0] < 0) & (B[0] < 0)).sum(),
                             (G[0] * B[0] < 0).sum(), (G[0] * B[0] == 0).sum()]
    extra["P_common_modulation_product"] = [
        ci(x) for x in [(G[0] + B[0]) / 2, (G[0] - B[0]) / 2, G[0] * B[0]]
    ]
    extra["joint_complete"] = (main.visible.all(1) & rev.visible.all(1)).sum()
    extra["card"] = {
        card: [(rev.gpu[:, 0] == card).sum(), B[0][rev.gpu[:, 0] == card].mean()]
        for card in np.unique(rev.gpu[:, 0])
    }
    extra["levels"] = (rev.g[:, :2] - rev.g[:, 2:]).mean(0)
    extra["reversed_thresholds"] = [fx(100 * (rev.g < -t))[2].mean() for t in (.4, .6)]
    neg = coeff[:, 0, 0] < 0
    a, b, c = ref.y.T
    changes = [c - a, b - a, (b - a) * neg]
    tables["recover"] = [[(z > 0).sum(), (z < 0).sum(), (a + z).sum()] for z in changes]
    z = changes[-1]
    extra["policy"] = [
        a.sum(),
        neg.sum(), *ci(100 * z),
        binomtest(int((z > 0).sum()), int((z != 0).sum())).pvalue
    ]
    ok = ref.visible.all(1)
    extra["complete_reflection"] = [
        ok.sum(), L[0, ok].mean(), L[1, ok].mean(),
        reflection(ref.px)[2, ok].mean()
    ]
    spec = d.inputs["replica"]
    extra["projection"] = []
    for j in (0, 1):
        sl = slice(2 * j, 2 * j + 2)
        v = spec["diff"][:, sl]
        extra["projection"].append([
            spec["size"][:, sl].mean(), v[..., j].mean(), v[..., 1 - j].mean(),
            abs(v[..., 1 - j]).mean(), spec["within"][:, sl].mean()
        ])
    extra["reflection_rounding"] = {
        "distances": d.inputs["reflect"]["magnitude"].mean(0),
        "max_norm_difference": abs(d.inputs["reflect"]["energy"]).max(),
        "crossings": [(coeff[:, 0, k] * coeff[:, k + 1, k] < 0).sum() for k in [0, 1]],
        "negative_to_positive": (coeff[neg, 1, 0] > 0).sum()
    }
    pilot = []

    def effect(z, seed=789343, keep=None):
        x, y, diff = fx(z)
        return [x[keep].mean(), y[keep].mean(), *ci(diff, seed, keep)]

    for z in (d.axis.trace[..., 0], d.axis.trace[..., 6], d.axis.g, 100 * d.axis.y):
        pilot.append(effect(z, 673408))
    for z in (100 * main.visible, 100 * (main.px > 0), main.px):
        pilot.append(effect(z))
    wins = (Y[2] > 0).sum()
    losses = (Y[2] < 0).sum()
    pilot.append([wins, losses, binomtest(int(wins), int(wins + losses)).pvalue])
    ok = main.visible.all(1)
    extra["complete_original"] = ok.sum()
    for z in (main.px, 100 * main.y):
        pilot.append(effect(z, keep=ok))
    tables["pilot"] = pilot
    state = np.select([~main.visible, main.g < -.5, main.g > .5], [0, 1, 3], 2)
    cells = 4 * state[:, 2] + state[:, 1]
    transitions = np.bincount(cells, minlength=16).reshape(4, 4)
    extra["complete_transitions"] = np.bincount(cells[ok], minlength=16).reshape(4, 4)
    gain = transitions[:3, 3] - transitions[3, :3]
    tables["crossings"] = [[*v, gain[i], 100 * gain[i] / gain.sum()] if i < 3 else list(v)
                           for i, v in enumerate(transitions)]

    def match(l, h):
        x, y = main.centers[:, l], main.centers[:, h]
        norm = lambda z: np.linalg.norm(z[..., 0, :] - z[..., 1, :], axis=-1)
        scale = .5 * (norm(x) + norm(y))
        rms = lambda z: np.sqrt((z * z).sum(-1).mean(-1))
        return rms(x - y), rms(x - y[..., ::-1, :]), scale

    tables["centers"] = []
    rates = []
    for l, h, direct in (([2], [1], False), ([2], [1], True), ([2, 3], [0,
                                                                        1], False), ([1,
                                                                                      3], [0,
                                                                                           2], False)):
        a, b, scale = match(l, h)
        valid = np.isfinite(scale) & (scale > 0)
        if direct:
            valid &= (abs(state[:, l] - state[:, h]) == 2) & (state[:, l] != 0) & (state[:, h] != 0)
            extra["reversal_px"] = [np.median(a[valid]), np.median(b[valid])]
        smaller = (b < a) & valid
        flags = [smaller, smaller & (b <= scale / 4), smaller & (b <= scale / 2)]
        tables["centers"].append([
            valid.sum(), *[np.median(v[valid] / scale[valid]) for v in (a, b, np.minimum(a, b))],
            *[v.sum() for v in flags]
        ])
        if len(l) == 2:
            rates.append(np.stack([100 * v.mean(1) for v in flags]))
    extra["excess_match_any_quarter_half"] = [ci(v, keep=ok) for v in rates[0] - rates[1]]


def repeats(d, tables, extra):
    rows = []
    common = []
    for y in (False, True):
        for z in (d.repeat_sd35m, d.repeat_fluxdev):
            delta = np.subtract(*(100 * z.y if y else z.g).transpose(3, 0, 1, 2))
            avg = delta.mean((1, 2))
            rows.append([
                *ci(delta[:, :, 0].mean(1)), *ci(delta[:, :, 1].mean(1)), *ci(avg), *delta.mean((0, 2))
            ])
            if not y:
                common.append(avg)
                keep = z.visible.all((1, 2, 3))
                extra.setdefault("repeat_complete", []).append([keep.sum(), avg[keep].mean()])
    for i, p in enumerate(holm(list(map(pval, common)))):
        rows[i].append(p)
    tables["seeds"] = rows
    extra["repeat_model_difference"] = ci(common[0] - common[1])


def main():
    parser = argparse.ArgumentParser(
        description="Estimate the complete 13-group study from an external measurement directory.",
        epilog="Supply panel1024.json, records.jsonl.gz, input.csv, local.npz, training_maps.npz "
               "and the intervention input arrays. For individual runs, use effects.py."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for numerical estimates")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Python assertions must be enabled.")
    if args.output.exists() or not (args.input / "records.jsonl.gz").is_file():
        parser.error("Choose an external measurement directory and a new output directory.")
    observations = load(args.input)
    tables, diagnostics = {}, {}
    for compute in (endpoints, predictions, fixed, repeats):
        compute(observations, tables, diagnostics)
    args.output.mkdir(parents=True)
    for name, values in (("estimates", tables), ("diagnostics", diagnostics)):
        payload = json.dumps(values, indent=2, allow_nan=False, default=lambda x: x.tolist())
        (args.output / (name + ".json")).write_text(payload + "\n")


if __name__ == "__main__":
    main()
