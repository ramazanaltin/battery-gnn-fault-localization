#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Real-data experiment: in-service EV field data (Li et al., 2026)
=================================================================
Data: J. Li, Y. Che, S. Onori, W. Li, X. Hu, "Decoupling battery faults from
sparse voltage snapshots via cross-modal topology", Energy Storage Materials,
2026, DOI 10.1016/j.ensm.2026.105638.  Zenodo DOI 10.5281/zenodo.23980122
(CC BY 4.0).  99 in-service EVs, packs of 14 series-connected NMC cells,
500 s snapshots sampled at 0.1 Hz (50 points, 1 mV resolution), every cell
labelled 0 fault-free, 1 excessive inconsistency (EI), 2 abnormal
self-discharge (ASD), 3 abnormal capacity degradation (ACD), 4 internal short
circuit (ISC).

This script IMPORTS gnn_battery_v3.py and gnn_battery_v4.py and does not
modify them. Models (proposed heterogeneous GNN, parameter-matched node-wise
MLP, parameter-matched GCN), features, rule-based baseline, training loop,
metrics and conformal prediction are the v3/v4 code. New code only:

  * reading the field data and converting it to the v3 data format
    (V3.sensor_features with zero pack current: the release has no current);
  * "standard" layout  = the 14 measured cell voltages;
    "interleaved" layout = 15 virtual sensors formed from the measured cell
    voltages with the v3 measurement matrix (end sensors one cell, others two
    neighbouring cells): y = H v. Measurement noise is the real one.
  * single-label target as in v3: snapshots with no faulty cell (label 0) or
    exactly one faulty cell (label 1 + cell index). Snapshots with 2-4 faulty
    cells are excluded (v3 heads are single-label).
  * optional semi-real sensor faults (--inject_frac): copies of fault-free
    snapshots of the same split get a constant offset of 5-20 mV (random
    sign) on one sensor for the whole window -> label 1 + N + sensor.
  * split (default "stratblock"): within each fault type the snapshots are cut
    into contiguous blocks along the file order (55/15/15/15 % train/val/cal/
    test). The release has no vehicle identifiers; contiguous blocks reduce
    leakage between neighbouring snapshots of the same vehicle, stratification
    keeps every fault type in every split. "--split block" (plain contiguous)
    and "--split random" are available for comparison.

Usage (Colab, same folder as gnn_battery_v3.py and gnn_battery_v4.py):
    !unrar x "Data & Code.rar"            # or upload the extracted folder
    !python gnn_battery_real.py --data "Data & Code" --quick
    !python gnn_battery_real.py --data "Data & Code"
Outputs: results_real.json, summary_real.txt, tables_real.csv, predictions_real.npz
"""

import argparse
import glob
import json
import os
import time
import zlib

import numpy as np

import gnn_battery_v3 as V3
import gnn_battery_v4 as V4

REAL_TYPES = {0: "healthy", 1: "EI", 2: "ASD", 3: "ACD", 4: "ISC", 5: "sensor_offset"}


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------
def load_field_data(root):
    ids = sorted(int(os.path.basename(f)[:-4]) for f in glob.glob(os.path.join(root, "Label", "*.csv")))
    if not ids:
        raise SystemExit(f"no label files under {root}/Label")
    V = np.stack([np.loadtxt(os.path.join(root, "Data", f"{k}.csv"), delimiter=",", skiprows=1)
                  for k in ids]).astype(np.float64) / 1000.0          # mV -> V, (S, T, N)
    L = np.stack([np.loadtxt(os.path.join(root, "Label", f"{k}.csv"), delimiter=",", skiprows=1)
                  for k in ids]).astype(int)                          # (S, N)
    return np.array(ids), V.transpose(0, 2, 1), L                       # V: (S, N, T)


def single_label(L):
    """Keep snapshots with 0 or 1 faulty cell. Returns mask, y (0 / 1+cell), real type."""
    nf = (L > 0).sum(1)
    keep = nf <= 1
    cell = np.argmax(L > 0, axis=1)
    y = np.where(nf == 1, 1 + cell, 0)
    rtype = np.where(nf == 1, L[np.arange(len(L)), cell], 0)
    return keep, y, rtype


def split_indices(n, mode, rng, strata=None, fr=(0.55, 0.15, 0.15, 0.15)):
    """block: contiguous in file order; stratblock: contiguous in file order within
    each fault type (keeps the class balance, limits leakage); random: shuffled."""
    groups = [np.arange(n)] if (mode != "stratblock" or strata is None) else \
        [np.where(strata == k)[0] for k in np.unique(strata)]
    out = {k: [] for k in ("train", "val", "cal", "test")}
    for g in groups:
        idx = g if mode in ("block", "stratblock") else rng.permutation(g)
        c = np.cumsum([int(round(f * len(idx))) for f in fr[:-1]])
        for k, sl in zip(out, (idx[:c[0]], idx[c[0]:c[1]], idx[c[1]:c[2]], idx[c[2]:])):
            out[k].append(sl)
    return {k: np.sort(np.concatenate(v)) for k, v in out.items()}


def make_real_set(name, Vc, y, rtype, layout, rng, inject_frac, q_nom=1.0):
    """Vc: (S, N, T) cell voltages [V]. Returns a v3-format set."""
    S, N, T = Vc.shape
    H = V3.build_layout(N, layout)
    M = H.shape[0]
    meas = np.einsum("mn,snt->smt", H, Vc)
    lab, rt = y.copy(), rtype.copy()
    if inject_frac > 0:
        h = np.where(y == 0)[0]
        pick = rng.choice(h, size=int(inject_frac * len(h)), replace=False) if len(h) else h
        extra = meas[pick].copy()
        js = rng.integers(0, M, len(pick))
        off = rng.uniform(5e-3, 20e-3, len(pick)) * rng.choice([-1, 1], len(pick))
        extra[np.arange(len(pick)), js, :] += off[:, None]
        meas = np.concatenate([meas, extra])
        lab = np.concatenate([lab, 1 + N + js])
        rt = np.concatenate([rt, np.full(len(pick), 5)])
    d = dict(meas=meas.astype(np.float32), cur=np.zeros((len(meas), T), np.float32), H=H)
    s = dict(name=name, N=N, M=M, P=1, layout=layout, H=H, Xs=V3.sensor_features(d, q_nom),
             meas=meas.astype(np.float32),
             y=lab.astype(np.int64), ftype=rt.astype(np.int64), sev=np.zeros(len(lab), np.float32),
             g=V3.graph_info(H))
    return V4.add_gcn_graph(s)



# -----------------------------------------------------------------------------
# Literature baseline: Kang et al. (2019), J. Power Sources 417, 132-144,
# doi:10.1016/j.jpowsour.2019.01.058. Correlation coefficients between the
# readings of adjacent sensors of the interleaved topology; the location of the
# abnormal coefficients isolates the fault. With our H, sensors j and j+1 share
# block j, so (pair k = sensors k, k+1):
#   sensor j fault -> pairs {j-1, j} abnormal
#   block  b fault -> pairs {b-1, b+1} abnormal, pair b stays correlated
# The threshold on the coefficient is tuned on the validation split.
# -----------------------------------------------------------------------------
def kang_corr(meas):
    x = meas - meas.mean(-1, keepdims=True)
    num = (x[:, :-1] * x[:, 1:]).sum(-1)
    den = np.sqrt((x[:, :-1] ** 2).sum(-1) * (x[:, 1:] ** 2).sum(-1))
    r = np.where(den > 0, num / np.maximum(den, 1e-30), 1.0)
    return np.clip(r, -1, 1)                                  # (S, N) pairs


def kang_templates(N):
    M = N + 1
    T = []
    for b in range(N):                                        # labels 1..N
        t = np.zeros(N)
        for k in (b - 1, b + 1):
            if 0 <= k < N:
                t[k] = 1
        T.append(t)
    for j in range(M):                                        # labels N+1..N+M
        t = np.zeros(N)
        for k in (j - 1, j):
            if 0 <= k < N:
                t[k] = 1
        T.append(t)
    return np.array(T)


def kang_predict(meas, theta):
    S, M, _ = meas.shape
    N = M - 1
    r = kang_corr(meas)
    z = (r < theta).astype(float)
    T = kang_templates(N)
    ham = np.abs(z[:, None, :] - T[None]).sum(-1)             # (S, N+M)
    soft = (1 - r) @ T.T - (1 - r) @ (1 - T).T * 1e-3         # tie-break
    score = -ham + 1e-3 * soft
    pred = 1 + score.argmax(1)
    pred[z.sum(1) == 0] = 0
    return pred


def kang_fit_theta(meas, y):
    r = kang_corr(meas)
    cands = np.unique(np.quantile(r.min(1), np.linspace(0.01, 0.99, 99)))
    accs = [(kang_predict(meas, t) == y).mean() for t in cands]
    return cands[int(np.argmax(accs))]

# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------
def metrics_real(y, p, rtype, N, prob=None, qs=None):
    m = V3.metrics(y, p, N)
    m["macro_f1_location"] = V4.macro_f1(y, p)
    for k, nm in REAL_TYPES.items():
        msk = rtype == k
        if msk.any():
            m[f"acc_{nm}"] = float((y[msk] == p[msk]).mean())
            m[f"n_{nm}"] = int(msk.sum())
    if prob is not None and qs:
        for a, q in qs.items():
            cov, size = V3.conformal_eval(prob, y, q)
            m[f"cov@{a}"], m[f"size@{a}"] = cov, size
    return m


def summarize(results, models, layouts, alphas):
    keys = ["acc", "acc_healthy", "acc_block", "acc_sensor", "cell_vs_sensor", "false_alarm",
            "macro_f1_location", "acc_EI", "acc_ASD", "acc_ACD", "acc_ISC", "acc_sensor_offset"]
    for a in alphas:
        keys += [f"cov@{a}", f"size@{a}"]
    lines, csv = [], ["layout,model,metric,mean,std,n_seeds"]
    for lay in layouts:
        lines.append("\n" + "=" * 100 + f"\nlayout = {lay}   (mean ± std over seeds; accuracies in %)\n" + "=" * 100)
        for k in keys:
            row = f"{k:<20}"
            for mname in models:
                vals = [r[lay][mname][k] for r in results["runs"]
                        if lay in r and mname in r[lay] and k in r[lay][mname]]
                if not vals:
                    row += f"{'-':>22}"
                    continue
                a = np.array(vals, float)
                f = 1 if k.startswith("size") else 100
                row += f"{mname + ' ' + format(a.mean()*f, '.2f') + '±' + format(a.std()*f, '.2f'):>22}"
                csv.append(f"{lay},{mname},{k},{a.mean():.5f},{a.std():.5f},{len(a)}")
            lines.append(row)
    return "\n".join(lines), "\n".join(csv)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="Data & Code", help="extracted Zenodo folder")
    ap.add_argument("--layouts", nargs="+", default=["standard", "interleaved"])
    ap.add_argument("--models", nargs="+", default=["rule", "kang", "nodemlp", "gcn", "hetgnn"])
    ap.add_argument("--split", default="stratblock", choices=["stratblock", "block", "random"])
    ap.add_argument("--inject_frac", type=float, default=0.5,
                    help="fraction of fault-free snapshots copied with a sensor offset (0 = off)")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.1, 0.05])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tag", default="real")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no_torch", action="store_true", help="data + rule baseline only (pipeline check)")
    args = ap.parse_args()
    if args.quick:
        args.epochs, args.seeds = 3, [0]
        args.tag += "_quick"

    ids, Vc, L = load_field_data(args.data)
    keep, y_all, rt_all = single_label(L)
    print(f"field data: {len(ids)} snapshots, {Vc.shape[1]} cells x {Vc.shape[2]} samples; "
          f"kept {keep.sum()} with <=1 faulty cell", flush=True)
    for k, nm in REAL_TYPES.items():
        if k < 5:
            print(f"   {nm:<8} {(rt_all[keep] == k).sum():5d}")
    ids, Vc, y_all, rt_all = ids[keep], Vc[keep], y_all[keep], rt_all[keep]

    neural = [m for m in args.models if m not in ("rule", "kang")] if not args.no_torch else []
    if neural:
        import torch
        import torch.nn as nn
        GraphNet, _ = V3.build_models(torch, nn, drop=args.dropout)
        GCNNet, dg, p_target, p_gcn = V4.build_gcn(torch, nn, GraphNet, args.dropout)
        print(f"parameters: proposed GNN = node-wise MLP = {p_target}, GCN = {p_gcn}", flush=True)

    results = {"args": vars(args), "data": "Li et al. 2026, zenodo 10.5281/zenodo.23980122",
               "runs": []}
    saved = {}
    for seed in args.seeds:
        print(f"\n=== seed {seed} ===", flush=True)
        rng = np.random.default_rng(5000 + seed)
        sp = split_indices(len(ids), args.split, rng, strata=rt_all)
        run = {"seed": seed, "split_sizes": {k: int(len(v)) for k, v in sp.items()}}
        for lay in args.layouts:
            t0 = time.time()
            sets = {}
            for part, idx in sp.items():
                srng = np.random.default_rng(zlib.crc32(f"{seed}|{lay}|{part}".encode()))
                sets[part] = make_real_set(f"{lay}:{part}", Vc[idx], y_all[idx], rt_all[idx], lay,
                                           srng, args.inject_frac)
            te, va, ca = sets["test"], sets["val"], sets["cal"]
            print(f"  [{lay}] sets built in {time.time()-t0:.1f}s; sizes "
                  + ", ".join(f"{k}={len(v['y'])}" for k, v in sets.items()), flush=True)
            run[lay] = {}
            if "rule" in args.models:
                tau = V3.rule_fit_tau(va["Xs"], va["H"], va["y"])
                p = V3.rule_predict(te["Xs"], te["H"], tau)
                run[lay]["rule"] = metrics_real(te["y"], p, te["ftype"], te["N"])
                saved[("rule", lay, seed)] = dict(y=te["y"], pred=p, ftype=te["ftype"])
            if "kang" in args.models and lay == "interleaved":
                th = kang_fit_theta(va["meas"], va["y"])
                p = kang_predict(te["meas"], th)
                run[lay]["kang"] = metrics_real(te["y"], p, te["ftype"], te["N"])
                saved[("kang", lay, seed)] = dict(y=te["y"], pred=p, ftype=te["ftype"])
                print(f"     kang theta={th:.3f} test acc {run[lay]['kang']['acc']:.4f}", flush=True)
            for mname in neural:
                print(f"  [{lay}] -> training {mname}", flush=True)
                model = {"hetgnn": lambda: GraphNet(isolated=False),
                         "nodemlp": lambda: GraphNet(isolated=True),
                         "gcn": lambda: GCNNet(dg)}[mname]()
                model = V3.train_model(model, torch, [sets["train"]], [va], args, seed)
                pc = V3.predict_proba(model, torch, ca)
                qs = {a: V3.conformal_qhat(pc, ca["y"], a) for a in args.alphas}
                prob = V3.predict_proba(model, torch, te)
                run[lay][mname] = metrics_real(te["y"], prob.argmax(1), te["ftype"], te["N"], prob, qs)
                saved[(mname, lay, seed)] = dict(y=te["y"], pred=prob.argmax(1), ftype=te["ftype"],
                                                 prob=prob.astype(np.float16))
                print(f"     test acc {run[lay][mname]['acc']:.4f}", flush=True)
        results["runs"].append(run)

    txt, csv = summarize(results, [m for m in args.models if m in ("rule", "kang") or m in neural],
                         args.layouts, args.alphas)
    head = (f"Real field data (Li et al. 2026), split={args.split}, inject_frac={args.inject_frac}, "
            f"seeds={args.seeds}\nper-type accuracies are exact localisation accuracies on the test split")
    print(head + txt)
    with open(f"summary_{args.tag}.txt", "w") as f:
        f.write(head + txt + "\n")
    with open(f"tables_{args.tag}.csv", "w") as f:
        f.write(csv + "\n")
    with open(f"results_{args.tag}.json", "w") as f:
        json.dump(results, f, indent=1)
    np.savez_compressed(f"predictions_{args.tag}.npz",
                        **{f"{m}__{lay}__seed{s}__{k}": v for (m, lay, s), rec in saved.items()
                           for k, v in rec.items()})
    print(f"\nsaved: summary_{args.tag}.txt, tables_{args.tag}.csv, results_{args.tag}.json, "
          f"predictions_{args.tag}.npz")


if __name__ == "__main__":
    main()
