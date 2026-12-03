"""Run every experiment in the README and write results/results.json + results/tables.md.

    python experiments/run_all.py            # full run (100 repeats, ~25 min on a laptop)
    python experiments/run_all.py --quick    # 10 repeats, for a smoke test
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from egofraud import data
from egofraud.features import (DEGREE_ONE_FEATURES, EXTRA_FEATURES, FEATURES_9, FEATURES_12,
                               TRIANGLE_FEATURES, build_graph, extra_features, indices_table,
                               to_features)
from egofraud.protocol import evaluate, fit_eval_fixed, tune_rf

OUT = data.ROOT / "results"


def featurise(edges, users, now=None, extra=False):
    g = build_graph(edges)
    ix = indices_table(g, users)
    X = to_features(ix)
    if extra:
        X = X.join(extra_features(g, edges, users, now))
    return X, ix


def describe(ix, y):
    """A small version of the paper's Table 1."""
    rows = {}
    for name, cls in (("normal", 0), ("fraud", 1)):
        d = ix.loc[y[y == cls].index]
        k2 = d[d.k >= 2]
        rows[name] = {
            "users": len(d),
            "k = 1": f"{(d.k == 1).mean():.1%}",
            "median k (k ≥ 2)": float(k2.k.median()),
            "never rated anyone (k_out = 0)": f"{(d.k_out == 0).mean():.1%}",
            "k_out = 1 (k ≥ 2)": f"{(k2.k_out == 1).mean():.1%}",
            "median s/k": round(float(d.s_per_k.median()), 3),
            "C = 0 (k ≥ 2)": f"{(k2.clustering == 0).mean():.1%}",
            "CYP = 0 (has a triangle)": f"{(d[d.ff + d.cy > 0].cycle_prob == 0).mean():.1%}",
            "WSP == SP": f"{(np.isclose(d.wsp, d.sp) | d.sp.isna()).mean():.1%}",
        }
    return rows


def main(repeats):
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    res = {"repeats": repeats}
    rf = {}
    feats = {}

    for name in data.DATASETS:
        edges = data.load(name)
        y = data.label_users(edges, min_ratings=1)
        X, ix = featurise(edges, y.index.tolist(), extra=True)
        feats[name] = (edges, X, y, ix)
        model, params = tune_rf(X[FEATURES_12], y)
        rf[name] = model
        res.setdefault("tuned_params", {})[name] = params
        res.setdefault("describe", {})[name] = describe(ix, y)
        print(f"[{time.time() - t0:.0f}s] {name}: {len(y)} users, {y.sum()} fraud, params {params}", flush=True)

    # E1: paper replication
    for name, (edges, X, y, ix) in feats.items():
        e = res.setdefault("e1_replication", {}).setdefault(name, {})
        e["12 features"] = evaluate(rf[name], X[FEATURES_12], y, repeats, importance=True)
        e["9 features (no triangles)"] = evaluate(rf[name], X[FEATURES_9], y, repeats, importance=True)
        keep = ix.k >= 2
        f10 = [f for f in FEATURES_12 if f not in DEGREE_ONE_FEATURES]
        f7 = [f for f in f10 if f not in TRIANGLE_FEATURES]
        e["10 features, k>=2 users"] = evaluate(rf[name], X.loc[keep, f10], y[keep], repeats)
        e["7 features, k>=2 users"] = evaluate(rf[name], X.loc[keep, f7], y[keep], repeats)
        print(f"[{time.time() - t0:.0f}s] E1 {name} done", flush=True)

    r2 = max(10, repeats // 3)
    # E2: label threshold sensitivity
    for name, (edges, X, y, ix) in feats.items():
        for m in (2, 3, 5):
            ym = data.label_users(edges, min_ratings=m)
            res.setdefault("e2_min_ratings", {}).setdefault(name, {})[f"min {m} ratings"] = \
                evaluate(rf[name], X.loc[ym.index, FEATURES_12], ym, r2)
    print(f"[{time.time() - t0:.0f}s] E2 done", flush=True)

    # E3: baselines and other learners on the same 12 features
    for name, (edges, X, y, ix) in feats.items():
        e = res.setdefault("e3_baselines", {}).setdefault(name, {})
        deg = pd.DataFrame({"k": ix.k, "k_in": ix.k_in, "k_out": ix.k_out}).loc[y.index]
        e["RF on raw degrees (k, k_in, k_out)"] = evaluate(
            RandomForestClassifier(300, max_depth=6, random_state=0, n_jobs=-1), deg, y, r2)
        e["logistic regression, 12 features"] = evaluate(
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), X[FEATURES_12], y, r2)
        e["hist gradient boosting, 12 features"] = evaluate(
            HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300, random_state=0),
            X[FEATURES_12], y, r2)
        e["RF, 12 features (paper)"] = res["e1_replication"][name]["12 features"]
    print(f"[{time.time() - t0:.0f}s] E3 done", flush=True)

    # E4: temporal split: past graph -> future label
    for name in data.DATASETS:
        edges = feats[name][0]
        past, yf, cutoff = data.temporal_split(edges, 0.6)
        Xp, _ = featurise(past, yf.index.tolist(), now=past["t"].max(), extra=True)
        e = res.setdefault("e4_temporal", {}).setdefault(name, {"cutoff": str(cutoff.date())})
        e["12 features"] = evaluate(rf[name], Xp[FEATURES_12], yf, repeats)
        e["12 + 6 extra features"] = evaluate(rf[name], Xp[FEATURES_12 + EXTRA_FEATURES], yf, repeats,
                                              importance=True)
        e["6 extra features only"] = evaluate(rf[name], Xp[EXTRA_FEATURES], yf, repeats)
    print(f"[{time.time() - t0:.0f}s] E4 done", flush=True)

    # E5: extra features on the random split
    for name, (edges, X, y, ix) in feats.items():
        res.setdefault("e5_extra_random", {})[name] = {
            "12 features": res["e1_replication"][name]["12 features"],
            "12 + 6 extra features": evaluate(rf[name], X[FEATURES_12 + EXTRA_FEATURES], y, repeats),
        }
    print(f"[{time.time() - t0:.0f}s] E5 done", flush=True)

    # E6: train on one platform, test on the other
    for a, b in (("otc", "alpha"), ("alpha", "otc")):
        _, Xa, ya, _ = feats[a]
        _, Xb, yb, _ = feats[b]
        runs = [fit_eval_fixed(rf[a], Xa[FEATURES_12], ya, Xb[FEATURES_12], yb, seed=s) for s in range(r2)]
        res.setdefault("e6_transfer", {})[f"{a} -> {b}"] = {
            "roc_mean": float(np.mean([r["roc"] for r in runs])),
            "pr_mean": float(np.mean([r["pr"] for r in runs])),
            "in-domain roc": res["e1_replication"][b]["12 features"]["roc_mean"],
        }
    print(f"[{time.time() - t0:.0f}s] E6 done", flush=True)

    res["runtime_s"] = round(time.time() - t0)
    (OUT / "results.json").write_text(json.dumps(res, indent=2, default=str))
    (OUT / "tables.md").write_text(tables(res))
    print(f"wrote results/ in {res['runtime_s']}s")


def fmt(r):
    return (f"{r['roc_mean']:.3f} ± {r['roc_sd']:.3f}", f"{r['pr_mean']:.3f} ± {r['pr_sd']:.3f}",
            f"{r['p_at_10']:.2f}")


def tables(res):
    L = [f"# Results ({res['repeats']} repeats unless noted)\n"]
    L.append("## Descriptive statistics\n")
    for name, d in res["describe"].items():
        keys = list(d["normal"])
        L += [f"**{name}**\n", "| | normal | fraud |", "|---|---|---|"]
        L += [f"| {k} | {d['normal'][k]} | {d['fraud'][k]} |" for k in keys]
        L.append("")
    for key, title in (("e1_replication", "E1 Paper replication"), ("e2_min_ratings", "E2 Label threshold"),
                       ("e3_baselines", "E3 Baselines"), ("e5_extra_random", "E5 Extra features, random split")):
        L += [f"## {title}\n", "| dataset | setting | users (fraud) | ROC AUC | PR AUC | P@10% |", "|---|---|---|---|---|---|"]
        for name, d in res[key].items():
            for setting, r in d.items():
                roc, pr, p10 = fmt(r)
                L.append(f"| {name} | {setting} | {r['pos'] + r['neg']} ({r['pos']}) | {roc} | {pr} | {p10} |")
        L.append("")
    L += ["## E4 Temporal split (past graph, future label)\n",
          "| dataset | cutoff | setting | users (fraud) | ROC AUC | PR AUC | P@10% |", "|---|---|---|---|---|---|---|"]
    for name, d in res["e4_temporal"].items():
        for setting, r in d.items():
            if setting == "cutoff":
                continue
            roc, pr, p10 = fmt(r)
            L.append(f"| {name} | {d['cutoff']} | {setting} | {r['pos'] + r['neg']} ({r['pos']}) | {roc} | {pr} | {p10} |")
    L += ["", "## E6 Transfer\n", "| train -> test | ROC AUC | PR AUC | in-domain ROC AUC |", "|---|---|---|---|"]
    for k, r in res["e6_transfer"].items():
        L.append(f"| {k} | {r['roc_mean']:.3f} | {r['pr_mean']:.3f} | {r['in-domain roc']:.3f} |")
    L += ["", "## Permutation importance (ROC AUC drop)\n"]
    for name in res["e1_replication"]:
        imp = res["e1_replication"][name]["12 features"]["importance"]
        top = sorted(imp.items(), key=lambda kv: -kv[1])
        L.append(f"- **{name}, 12 features:** " + ", ".join(f"`{k}` {v:.3f}" for k, v in top[:6]))
        imp = res["e4_temporal"][name]["12 + 6 extra features"]["importance"]
        top = sorted(imp.items(), key=lambda kv: -kv[1])
        L.append(f"- **{name}, temporal, 18 features:** " + ", ".join(f"`{k}` {v:.3f}" for k, v in top[:6]))
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    main(10 if a.quick else 100)
