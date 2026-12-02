#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Robustness and baseline experiments (v4)
========================================
This module IMPORTS gnn_battery_v3.py and does not modify it. All v3 code
paths (simulator, features, models, training, metrics, conformal) are reused
as they are. New code is limited to:

  A. simulate_ext()      - v3 simulator + (i) optional healthy history segment
                           before the observation window, (ii) faults present
                           from the start of the window, (iii) scaled noise and
                           parameter spread. With default arguments it is
                           bit-identical to v3.simulate() (checked by selftest).
  B. sensor_features_ref() - v3 features, but the baseline (initial level and
                           current regression) is estimated on an independent
                           healthy history segment instead of the first 20 %
                           of the window.
  C. GCN baseline        - Kipf-Welling propagation on the homogeneous
                           block+sensor graph, same encoders/heads/inputs/targets
                           as the proposed model, width chosen to match the
                           parameter count.
  D. Extended metrics    - per physical fault type accuracy, macro-F1,
                           conformal coverage/set size per fault type.
  E. CPU benchmark       - preprocessing and inference time, memory.

Data
----
Train/val/cal/test sets of the nominal experiment are generated with exactly
the same calls and RNG stream as gnn_battery_v3.main() (seed 1000+s), so the
nominal data are identical to v3. If predictions_v3_<tag>.npz is in the
folder, the labels and severities are compared with the saved v3 ones.
Robustness sets use an independent RNG stream (seed 20000+s) and are never
used for training, validation or calibration. All models are retrained here;
no v3 result is reused.

Scenarios (evaluated on models trained only on nominal 12S1P data)
------------------------------------------------------------------
  nominal          v3 test sets (all test configurations)
  late_noref       ext. simulator, fault onset 20-60 % (as v3), v3 features
                   -> sanity check that the extended simulator matches nominal
  late_ref         same samples, baseline from an independent healthy history
  early_noref      fault present from the first sample of the window,
                   v3 features (no healthy reference available)
  early_ref        same samples, baseline from an independent healthy history
                   recorded just before the fault
  noise_xK         voltage/current noise std x K           (K = --noise_scale)
  spread_xK        capacity/resistance/SOC spread x K      (K = --spread_scale)
  noise_spread_xK  both

Usage (Colab, same folder as gnn_battery_v3.py and ocv_chen2020.csv)
---------------------------------------------------------------------
    !python gnn_battery_v4.py --quick                       # smoke test
    !python gnn_battery_v4.py --layout interleaved          # tag int
    !python gnn_battery_v4.py --layout standard             # tag std
"""

import argparse
import dataclasses
import hashlib
import json
import os
import platform
import threading
import time

import numpy as np

import gnn_battery_v3 as V3

FT_NAMES = {0: "healthy", 1: "isc", 2: "contact", 3: "offset"}


# =============================================================================
# A. Extended simulator (v3 physics, copied 1:1; extensions marked EXT)
# =============================================================================
def simulate_ext(n_samples, n_blocks, n_par, layout, cfg, rng, chunk=1000,
                 onset_mode="v3", t_ref=0):
    """onset_mode: "v3"    onset ~ U(onset_min, onset_max) * T inside the window
                   "start" fault present from the first sample of the window
       t_ref:      length [s] of a healthy history segment simulated BEFORE the
                   window (same pack, same current profile family). 0 = none.
       With onset_mode="v3" and t_ref=0 the RNG stream and the output are
       identical to V3.simulate()."""
    assert onset_mode in ("v3", "start")
    assert t_ref % cfg.ds == 0
    H = V3.build_layout(n_blocks, layout)
    M = H.shape[0]
    T = cfg.t_window
    Td = T // cfg.ds
    Tr = t_ref                                   # EXT
    Ttot = Tr + T                                # EXT
    Trd = Tr // cfg.ds                           # EXT
    meas_all = np.zeros((n_samples, M, Td), dtype=np.float32)
    cur_all = np.zeros((n_samples, Td), dtype=np.float32)
    meas_ref = np.zeros((n_samples, M, Trd), dtype=np.float32)   # EXT
    cur_ref = np.zeros((n_samples, Trd), dtype=np.float32)       # EXT
    label_all = np.zeros(n_samples, dtype=np.int64)
    ftype_all = np.zeros(n_samples, dtype=np.int64)
    sev_all = np.zeros(n_samples, dtype=np.float32)

    for c0 in range(0, n_samples, chunk):
        B = min(chunk, n_samples - c0)
        N, P = n_blocks, n_par
        Q = cfg.q_nom * (1 + cfg.cap_sigma * rng.standard_normal((B, N, P)))
        R0 = cfg.r0 * (1 + cfg.r_sigma * rng.standard_normal((B, N, P)))
        R1 = cfg.r1 * (1 + cfg.r_sigma * rng.standard_normal((B, N, P)))
        R2 = cfg.r2 * (1 + cfg.r_sigma * rng.standard_normal((B, N, P)))
        a1 = np.exp(-cfg.dt / cfg.tau1)
        a2 = np.exp(-cfg.dt / cfg.tau2)
        soc = (rng.uniform(0.4, 0.8, (B, 1, 1))
               + cfg.soc_sigma * rng.standard_normal((B, N, P)))
        v1 = np.zeros((B, N, P))
        v2 = np.zeros((B, N, P))

        ftype = rng.choice(4, size=B, p=[0.25, 0.25, 0.25, 0.25])
        fblock = rng.integers(0, N, size=B)
        fcell = rng.integers(0, P, size=B)
        fsensor = rng.integers(0, M, size=B)
        onset = (rng.uniform(cfg.onset_min, cfg.onset_max, B) * T).astype(int)
        if onset_mode == "start":                                # EXT
            onset = np.zeros(B, dtype=int)
        onset = onset + Tr                                       # EXT (absolute index)
        r_isc = np.exp(rng.uniform(np.log(cfg.r_isc_min),
                                   np.log(cfg.r_isc_max), B))
        dr = rng.uniform(cfg.dr_contact_min, cfg.dr_contact_max, B)
        off = rng.uniform(cfg.offset_min, cfg.offset_max, B) \
            * rng.choice([-1, 1], B)
        bidx = np.arange(B)

        I_pack = V3.current_profile(rng, B, Ttot, cfg.q_nom, cfg.dt)   # EXT Ttot
        i_bias = rng.uniform(-cfg.i_bias_max, cfg.i_bias_max, (B, 1))

        Vb_raw = np.zeros((B, N, Ttot))
        for t in range(Ttot):
            I = I_pack[:, t]
            E = V3.ocv(soc, cfg.chemistry) - v1 - v2
            g = 1.0 / R0
            V = ((E * g).sum(-1) - I[:, None]) / g.sum(-1)
            Ik = (E - V[..., None]) * g
            i_int = Ik.copy()
            act = (ftype == 1) & (t >= onset)
            if act.any():
                bb = bidx[act]
                i_int[bb, fblock[act], fcell[act]] += \
                    V3.ocv(soc[bb, fblock[act], fcell[act]], cfg.chemistry) \
                    / r_isc[act]
            Vm = V.copy()
            act = (ftype == 2) & (t >= onset)
            if act.any():
                Vm[bidx[act], fblock[act]] -= dr[act] * I[act]
            Vb_raw[:, :, t] = Vm
            v1 = a1 * v1 + R1 * (1 - a1) * i_int
            v2 = a2 * v2 + R2 * (1 - a2) * i_int
            soc = soc - i_int * cfg.dt / (3600.0 * Q)

        Y = np.einsum("mn,bnt->bmt", H, Vb_raw)
        tt = np.arange(Ttot)[None, :]
        act = ftype == 3
        if act.any():
            step = (tt >= onset[act, None]).astype(float) * off[act, None]
            Y[bidx[act], fsensor[act], :] += step
        Y += cfg.v_noise * rng.standard_normal(Y.shape)
        Y = np.round(Y / cfg.v_lsb) * cfg.v_lsb
        I_meas = I_pack + i_bias + cfg.i_noise * rng.standard_normal(I_pack.shape)

        Yw, Iw = Y[:, :, Tr:], I_meas[:, Tr:]                    # EXT window part
        Yd = Yw[:, :, :Td * cfg.ds].reshape(B, M, Td, cfg.ds).mean(-1)
        Id = Iw[:, :Td * cfg.ds].reshape(B, Td, cfg.ds).mean(-1)
        if Tr > 0:                                               # EXT history part
            meas_ref[c0:c0 + B] = Y[:, :, :Tr].reshape(B, M, Trd, cfg.ds).mean(-1)
            cur_ref[c0:c0 + B] = I_meas[:, :Tr].reshape(B, Trd, cfg.ds).mean(-1)

        lab = np.zeros(B, dtype=np.int64)
        isblk = (ftype == 1) | (ftype == 2)
        lab[isblk] = 1 + fblock[isblk]
        lab[ftype == 3] = 1 + N + fsensor[ftype == 3]
        sev = np.where(ftype == 1, r_isc,
                       np.where(ftype == 2, dr * 1e3,
                                np.where(ftype == 3, np.abs(off) * 1e3, 0.0)))
        sl = slice(c0, c0 + B)
        meas_all[sl] = Yd
        cur_all[sl] = Id
        label_all[sl] = lab
        ftype_all[sl] = ftype
        sev_all[sl] = sev

    out = dict(meas=meas_all, cur=cur_all, label=label_all, ftype=ftype_all,
               sev=sev_all, H=H, N=n_blocks, M=M, P=n_par, layout=layout)
    if Tr > 0:
        out["meas_ref"], out["cur_ref"] = meas_ref, cur_ref
    return out


# =============================================================================
# B. Features with an independent healthy reference
# =============================================================================
def _residual(meas, H):
    m = H.sum(1)
    per_blk = meas / m[None, :, None]
    return (per_blk - np.median(per_blk, axis=1, keepdims=True)) * 100.0


def sensor_features_ref(d, q_nom):
    """Same four channels as V3.sensor_features, but the initial level and the
    current regression (alpha, beta) are estimated on d['meas_ref'] /
    d['cur_ref'] (healthy history) instead of the first 20 % of the window."""
    H = d["H"]
    meas, cur = d["meas"], d["cur"]
    S, M, T = meas.shape
    r = _residual(meas, H)
    rr = _residual(d["meas_ref"], H)
    i = np.broadcast_to(cur[:, None, :] / q_nom, (S, M, T))
    ir = np.broadcast_to(d["cur_ref"][:, None, :] / q_nom, rr.shape)
    r0 = r - rr.mean(-1, keepdims=True)
    X0 = np.stack([np.ones_like(ir), ir], -1)
    G = np.einsum("smtk,smtl->smkl", X0, X0) + 1e-3 * np.eye(2)
    rhs = np.einsum("smtk,smt->smk", X0, rr)[..., None]
    coef = np.linalg.solve(G, rhs)[..., 0]
    e = r - (coef[..., 0:1] + coef[..., 1:2] * i)
    return np.stack([r, r0, e, i], axis=2).astype(np.float32)


# =============================================================================
# C. GCN baseline
# =============================================================================
def gcn_adjacency(H):
    """Symmetrically normalised adjacency with self loops (Kipf & Welling) on
    the homogeneous graph: nodes = [blocks; sensors], edges = series + measurement."""
    M, N = H.shape
    A = np.zeros((N + M, N + M))
    for b in range(N - 1):
        A[b, b + 1] = A[b + 1, b] = 1
    for j in range(M):
        for b in np.where(H[j] > 0)[0]:
            A[b, N + j] = A[N + j, b] = 1
    A = A + np.eye(N + M)
    dinv = 1.0 / np.sqrt(A.sum(1))
    return (dinv[:, None] * A * dinv[None, :]).astype(np.float32)


def add_gcn_graph(s):
    s["g"]["Ahat"] = gcn_adjacency(s["H"])
    return s


def build_gcn(torch, nn, GraphNet, drop, d=64, layers=3):
    """Returns GCNNet class and the hidden width that matches GraphNet's
    parameter count. Encoders, block-input construction, readout heads,
    residual connection, LayerNorm and dropout are the same as in GraphNet."""
    TempEnc = type(GraphNet().enc_s)

    def block_inputs(xs, g):
        L, R = g["left"], g["right"]
        return torch.cat([xs[:, L, :3], xs[:, R, :3], xs[:, L, 3:4]], 2)

    class GCNNet(nn.Module):
        def __init__(self, dg):
            super().__init__()
            self.enc_s, self.enc_b = TempEnc(4), TempEnc(7)
            self.inp, self.out = nn.Linear(d, dg), nn.Linear(dg, d)
            self.W = nn.ModuleList(nn.Linear(dg, dg) for _ in range(layers))
            self.ln = nn.ModuleList(nn.LayerNorm(dg) for _ in range(layers))
            self.drop = nn.Dropout(drop)

            def head(i):
                return nn.Sequential(nn.Linear(i, d), nn.ReLU(), nn.Dropout(drop),
                                     nn.Linear(d, 1))
            self.head_b, self.head_s, self.head_h = head(d), head(d), head(2 * d)

        def forward(self, xs, g):
            hs = self.enc_s(xs)
            hb = self.enc_b(block_inputs(xs, g))
            N = hb.shape[1]
            h = self.inp(torch.cat([hb, hs], 1))
            for W, ln in zip(self.W, self.ln):
                h = ln(h + self.drop(torch.relu(g["Ahat"] @ W(h))))
            h = self.out(h)
            hb, hs = h[:, :N], h[:, N:]
            allh = torch.cat([hb, hs], 1)
            pooled = torch.cat([allh.mean(1), allh.amax(1)], -1)
            return torch.cat([self.head_h(pooled), self.head_b(hb).squeeze(-1),
                              self.head_s(hs).squeeze(-1)], 1)

    def npar(m):
        return sum(p.numel() for p in m.parameters())

    target = npar(GraphNet(isolated=False))
    best = min(range(32, 257), key=lambda dg: abs(npar(GCNNet(dg)) - target))
    return GCNNet, best, target, npar(GCNNet(best))


GCN_DIFFERENCES = """GCN baseline vs proposed heterogeneous GNN
------------------------------------------------------------
Identical: data splits and RNG streams, node input features (sensor: 4 channels,
block: 7 channels), temporal 1-D CNN encoders (separate for block and sensor
inputs), number of propagation layers (3), residual connection + LayerNorm +
dropout (0.1) in every layer, readout heads (block score, sensor score,
healthy score from mean+max pooling), output classes (1 + N + M), loss,
optimiser, learning-rate schedule, epochs, early stopping, seeds.
Different (the architectural contrast that is being tested):
  1. One node type and one edge type: blocks and sensors share a single weight
     matrix per layer; the proposed model has type-specific self weights and
     relation-specific weights (sensor->block, block->sensor, block<->block).
  2. Aggregation: symmetric degree normalisation D^-1/2 (A+I) D^-1/2 over one
     merged neighbourhood (Kipf & Welling) instead of a separate mean over each
     relation.
  3. Width: the propagation layers run at hidden width dg (input/output
     projections 64<->dg) chosen so that the total parameter count matches the
     proposed model as closely as possible.
"""


# =============================================================================
# D. Extended metrics
# =============================================================================
def macro_f1(y, p):
    labels = np.union1d(y, p)
    f = []
    for c in labels:
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        den = 2 * tp + fp + fn
        f.append(2 * tp / den if den > 0 else 0.0)
    return float(np.mean(f))


def coarse(z, N):
    return np.where(z == 0, 0, np.where(z <= N, 1, 2))


def metrics_ext(y, p, ftype, N, prob=None, qs=None):
    m = V3.metrics(y, p, N)
    m["block_vs_sensor"] = m["cell_vs_sensor"]       # clearer name, same value
    m["macro_f1_location"] = macro_f1(y, p)
    m["macro_f1_coarse"] = macro_f1(coarse(y, N), coarse(p, N))
    for k, name in FT_NAMES.items():
        msk = ftype == k
        if msk.any():
            m[f"acc_{name}_loc"] = float((y[msk] == p[msk]).mean())
            m[f"acc_{name}_coarse"] = float((coarse(y[msk], N) == coarse(p[msk], N)).mean())
            m[f"n_{name}"] = int(msk.sum())
    if prob is not None and qs:
        for tag, q in qs.items():
            sets = prob >= 1.0 - q
            hit = sets[np.arange(len(y)), y]
            size = sets.sum(1)
            m[f"cov_{tag}"] = float(hit.mean())
            m[f"size_{tag}"] = float(size.mean())
            for k, name in FT_NAMES.items():
                msk = ftype == k
                if msk.any():
                    m[f"cov_{tag}_{name}"] = float(hit[msk].mean())
                    m[f"size_{tag}_{name}"] = float(size[msk].mean())
    return m


# =============================================================================
# Checks
# =============================================================================
def sample_hashes(Xs):
    return {hashlib.blake2b(x.tobytes(), digest_size=8).hexdigest() for x in Xs}


def check_disjoint(cal_sets, eval_sets):
    report = {}
    for cn, c in cal_sets.items():
        hc = sample_hashes(c["Xs"])
        for en, e in eval_sets.items():
            if e["Xs"].shape[1:] != c["Xs"].shape[1:]:
                continue
            ov = len(hc & sample_hashes(e["Xs"]))
            report[f"{cn} vs {en}"] = ov
            if ov:
                raise SystemExit(f"Calibration/test overlap: {cn} vs {en}: {ov} samples")
    return report


def check_v3_identity(tes, seed_index, tag):
    path = f"predictions_v3_{tag}.npz"
    if not os.path.exists(path):
        return "skipped (no %s)" % path
    z = np.load(path)
    res = {}
    for c, s in tes.items():
        k = f"rule__{c}__seed{seed_index}__"
        if k + "y" not in z.files:
            res[c] = "not in v3 file"
            continue
        ok = np.array_equal(z[k + "y"], s["y"]) and np.allclose(z[k + "sev"], s["sev"]) \
            and np.array_equal(z[k + "ftype"], s["ftype"])
        res[c] = "identical" if ok else "DIFFERENT"
    return res


def selftest(cfg):
    print("selftest ...", flush=True)
    for (N, P, lay) in [(4, 1, "interleaved"), (3, 2, "standard")]:
        a = V3.simulate(12, N, P, lay, cfg, np.random.default_rng(123))
        b = simulate_ext(12, N, P, lay, cfg, np.random.default_rng(123))
        for k in ("meas", "cur", "label", "ftype", "sev"):
            assert np.array_equal(a[k], b[k]), f"simulate_ext differs from v3 in {k}"
    d = V3.simulate(12, 5, 1, "interleaved", cfg, np.random.default_rng(7))
    nb = int(0.2 * d["meas"].shape[-1])
    d2 = dict(d, meas_ref=d["meas"][:, :, :nb], cur_ref=d["cur"][:, :nb])
    assert np.allclose(V3.sensor_features(d, cfg.q_nom), sensor_features_ref(d2, cfg.q_nom),
                       atol=1e-5), "sensor_features_ref differs from v3 features"
    e = simulate_ext(6, 4, 1, "interleaved", cfg, np.random.default_rng(9),
                     onset_mode="start", t_ref=360)
    assert e["meas_ref"].shape[-1] == 36 and e["meas"].shape[-1] == cfg.t_window // cfg.ds
    A = gcn_adjacency(V3.build_layout(4, "interleaved"))
    assert np.allclose(A, A.T)
    print("selftest passed: simulate_ext == v3.simulate, reference features == v3 "
          "features when the reference is the first 20 %, GCN adjacency symmetric",
          flush=True)


# =============================================================================
# E. CPU benchmark
# =============================================================================
def cpu_info():
    name = platform.processor() or "unknown"
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    name = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return dict(cpu=name, logical_cores=os.cpu_count(), platform=platform.platform(),
                python=platform.python_version())


def _peak_rss(fn):
    try:
        import psutil
    except ImportError:
        fn()
        return None, None
    proc = psutil.Process()
    base = proc.memory_info().rss
    peak = [base]
    stop = [False]

    def watch():
        while not stop[0]:
            peak[0] = max(peak[0], proc.memory_info().rss)
            time.sleep(0.0005)
    th = threading.Thread(target=watch)
    th.start()
    try:
        fn()
    finally:
        stop[0] = True
        th.join()
    return base, peak[0]


def benchmark(torch, models, cfg, layout, configs, batch_sizes, n_windows, seed=999):
    rows = []
    info = cpu_info()
    info["torch"] = torch.__version__
    info["torch_default_threads"] = torch.get_num_threads()
    default_threads = torch.get_num_threads()
    rng = np.random.default_rng(seed)
    for c in configs:
        N, P, lay = V3.parse_cfg(c, layout)
        d = V3.simulate(n_windows, N, P, lay, cfg, rng)
        # preprocessing: batched and per window
        t0 = time.perf_counter()
        Xs = V3.sensor_features(d, cfg.q_nom)
        t_batch = (time.perf_counter() - t0) / n_windows
        n1 = min(32, n_windows)
        t0 = time.perf_counter()
        for i in range(n1):
            V3.sensor_features({k: (v[i:i + 1] if k in ("meas", "cur") else v)
                                for k, v in d.items()}, cfg.q_nom)
        t_single = (time.perf_counter() - t0) / n1
        g_np = V3.graph_info(d["H"])
        g_np["Ahat"] = gcn_adjacency(d["H"])
        g = {k: torch.from_numpy(v) for k, v in g_np.items()}
        X = torch.from_numpy(Xs)
        for name, model in models.items():
            if name == "flat" and (N, d["M"]) != model._train_shape:
                continue
            model = model.cpu().eval()
            pbytes = sum(p.numel() * p.element_size() for p in model.parameters())
            act = [0]

            def hook(_m, _i, o):
                if torch.is_tensor(o):
                    act[0] += o.numel() * o.element_size()
            hs = [m.register_forward_hook(hook) for m in model.modules()
                  if len(list(m.children())) == 0]
            with torch.no_grad():
                model(X[:1], g)
            for h in hs:
                h.remove()
            for threads in sorted({1, default_threads}):
                torch.set_num_threads(threads)
                for bs in batch_sizes:
                    xb = X[:bs]
                    with torch.no_grad():
                        for _ in range(5):
                            model(xb, g)
                        times = []
                        t_end = time.perf_counter() + 2.0
                        while len(times) < 200 and (len(times) < 20 or time.perf_counter() < t_end):
                            t0 = time.perf_counter()
                            model(xb, g)
                            times.append(time.perf_counter() - t0)
                    times = np.array(times)

                    def run():
                        with torch.no_grad():
                            for _ in range(10):
                                model(xb, g)
                    base, peak = _peak_rss(run)
                    rows.append(dict(
                        config=c, model=name, threads=threads, batch_size=bs,
                        latency_ms_per_batch_median=float(np.median(times) * 1e3),
                        latency_ms_per_batch_p95=float(np.percentile(times, 95) * 1e3),
                        latency_ms_per_window=float(np.median(times) * 1e3 / bs),
                        preprocessing_ms_per_window_batched=float(t_batch * 1e3),
                        preprocessing_ms_per_window_single=float(t_single * 1e3),
                        parameter_memory_MB=pbytes / 2**20,
                        activation_sum_MB_bs1=act[0] / 2**20,
                        process_rss_MB=None if base is None else base / 2**20,
                        rss_increase_during_inference_MB=None if base is None else (peak - base) / 2**20,
                        n_repeats=int(len(times))))
    torch.set_num_threads(default_threads)
    return info, rows


# =============================================================================
# Main
# =============================================================================
def scenario_sets(c, layout, cfg, n, rng, t_ref, noise_scale, spread_scale):
    """Returns {name: set}. Every simulation uses the independent robustness RNG."""
    out = {}
    N, P, lay = V3.parse_cfg(c, layout)

    def pack(d, Xs, name):
        s = dict(name=name, N=N, M=d["M"], P=P, layout=lay, H=d["H"], Xs=Xs,
                 y=d["label"], ftype=d["ftype"], sev=d["sev"], g=V3.graph_info(d["H"]))
        return add_gcn_graph(s)

    d = simulate_ext(n, N, P, lay, cfg, rng, onset_mode="v3", t_ref=t_ref)
    out[f"late_noref:{c}"] = pack(d, V3.sensor_features(d, cfg.q_nom), f"late_noref:{c}")
    out[f"late_ref:{c}"] = pack(d, sensor_features_ref(d, cfg.q_nom), f"late_ref:{c}")
    d = simulate_ext(n, N, P, lay, cfg, rng, onset_mode="start", t_ref=t_ref)
    out[f"early_noref:{c}"] = pack(d, V3.sensor_features(d, cfg.q_nom), f"early_noref:{c}")
    out[f"early_ref:{c}"] = pack(d, sensor_features_ref(d, cfg.q_nom), f"early_ref:{c}")
    kn, ks = noise_scale, spread_scale
    variants = {
        f"noise_x{kn:g}": dict(v_noise=cfg.v_noise * kn, i_noise=cfg.i_noise * kn),
        f"spread_x{ks:g}": dict(cap_sigma=cfg.cap_sigma * ks, r_sigma=cfg.r_sigma * ks,
                                soc_sigma=cfg.soc_sigma * ks),
        f"noise_spread_x{kn:g}": dict(v_noise=cfg.v_noise * kn, i_noise=cfg.i_noise * kn,
                                      cap_sigma=cfg.cap_sigma * ks, r_sigma=cfg.r_sigma * ks,
                                      soc_sigma=cfg.soc_sigma * ks),
    }
    for vname, kw in variants.items():
        cfg2 = dataclasses.replace(cfg, **kw)
        d = simulate_ext(n, N, P, lay, cfg2, rng)
        out[f"{vname}:{c}"] = pack(d, V3.sensor_features(d, cfg.q_nom), f"{vname}:{c}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["12S1P"])
    ap.add_argument("--test", nargs="+",
                    default=["12S1P", "16S1P", "24S1P", "12S2P", "16S2P"])
    ap.add_argument("--layout", default="interleaved", choices=["interleaved", "standard"])
    ap.add_argument("--n_train", type=int, default=8000)
    ap.add_argument("--n_val", type=int, default=2000)
    ap.add_argument("--n_cal", type=int, default=2000)
    ap.add_argument("--n_test", type=int, default=3000)
    ap.add_argument("--n_robust", type=int, default=3000)
    ap.add_argument("--robust_configs", nargs="+", default=["12S1P"])
    ap.add_argument("--t_ref", type=int, default=360, help="healthy history length [s]")
    ap.add_argument("--noise_scale", type=float, default=2.0)
    ap.add_argument("--spread_scale", type=float, default=2.0)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.1, 0.05])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--models", nargs="+", default=["rule", "flat", "nodemlp", "hetgnn", "gcn"])
    ap.add_argument("--bench_configs", nargs="+", default=["12S1P", "24S1P"])
    ap.add_argument("--bench_batch_sizes", type=int, nargs="+", default=[1, 64])
    ap.add_argument("--bench_windows", type=int, default=256)
    ap.add_argument("--no_bench", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    tag = args.tag or {"interleaved": "int", "standard": "std"}[args.layout]
    defaults_used = (args.n_train, args.n_val, args.n_cal, args.n_test) == (8000, 2000, 2000, 3000)
    if args.quick:
        args.n_train, args.n_val, args.n_cal, args.n_test = 600, 200, 300, 300
        args.n_robust, args.epochs, args.seeds, args.bench_windows = 200, 3, [0], 64
        tag += "_quick"
        defaults_used = False

    cfg = V3.SimConfig(chemistry="chen2020")
    soc_t, v_t, q = V3.build_chen2020_ocv()
    V3.set_ocv_table(soc_t, v_t)
    cfg.q_nom = q
    selftest(cfg)

    import torch
    import torch.nn as nn
    GraphNet, Flat = V3.build_models(torch, nn, drop=args.dropout)
    GCNNet, dg, p_target, p_gcn = build_gcn(torch, nn, GraphNet, args.dropout)
    arch = GCN_DIFFERENCES + (f"\nParameter count: proposed GNN = {p_target}, node-wise MLP = "
                              f"{p_target}, GCN = {p_gcn} (hidden width dg = {dg}).\n")
    with open(f"gcn_architecture_v4_{tag}.txt", "w") as f:
        f.write(arch)
    print(arch, flush=True)

    cal0 = args.train[0]
    results = {"args": vars(args), "config": dataclasses.asdict(cfg), "runs": [],
               "gcn_hidden_width": dg, "params": {}}
    saved = {}
    bench_models = None

    for si, seed in enumerate(args.seeds):
        print(f"\n=== seed {seed} ===", flush=True)
        t0 = time.time()
        # ---- nominal data: identical calls and RNG stream as gnn_battery_v3.main()
        rng = np.random.default_rng(1000 + seed)
        trs = [V3.make_set(c, args.n_train, args.layout, cfg, rng) for c in args.train]
        vas = [V3.make_set(c, args.n_val, args.layout, cfg, rng) for c in args.train]
        cals = {c: V3.make_set(c, args.n_cal, args.layout, cfg, rng) for c in args.test}
        if cal0 not in cals:
            cals[cal0] = V3.make_set(cal0, args.n_cal, args.layout, cfg, rng)
        tes = {c: V3.make_set(c, args.n_test, args.layout, cfg, rng) for c in args.test}
        for s in trs + vas + list(cals.values()) + list(tes.values()):
            add_gcn_graph(s)
        identity = check_v3_identity(tes, si, tag.replace("_quick", "")) if defaults_used \
            else "skipped (non-default set sizes)"
        print("  v3 data identity check:", identity, flush=True)
        # ---- robustness data: independent RNG stream, never used for training/calibration
        rng_r = np.random.default_rng(20000 + seed)
        robust = {}
        for c in args.robust_configs:
            robust.update(scenario_sets(c, args.layout, cfg, args.n_robust, rng_r, args.t_ref,
                                        args.noise_scale, args.spread_scale))
        evals = dict(tes)
        evals.update(robust)
        disjoint = check_disjoint(cals, evals)
        print(f"  data generated in {time.time()-t0:.1f}s; calibration/test overlap: "
              f"{sum(disjoint.values())} samples", flush=True)
        run = {"seed": seed, "v3_identity": identity, "models": {}}

        def cal_for(name):
            base = name.split(":")[-1]
            return cals.get(base, cals[cal0])

        # ---- rule-based
        if "rule" in args.models:
            tau = V3.rule_fit_tau(vas[0]["Xs"], vas[0]["H"], vas[0]["y"])
            run["models"]["rule"] = {}
            for en, s in evals.items():
                p = V3.rule_predict(s["Xs"], s["H"], tau)
                run["models"]["rule"][en] = metrics_ext(s["y"], p, s["ftype"], s["N"])
                saved[("rule", en, si)] = dict(y=s["y"], pred=p, ftype=s["ftype"], sev=s["sev"])

        # ---- neural models
        for mname in [m for m in args.models if m != "rule"]:
            print(f"  -> training {mname}", flush=True)
            if mname == "hetgnn":
                model = GraphNet(isolated=False)
            elif mname == "nodemlp":
                model = GraphNet(isolated=True)
            elif mname == "gcn":
                model = GCNNet(dg)
            elif mname == "flat":
                model = Flat(trs[0]["M"], trs[0]["N"])
            else:
                raise ValueError(mname)
            model = V3.train_model(model, torch, trs, vas, args, seed)
            model._train_shape = (trs[0]["N"], trs[0]["M"])
            results["params"][mname] = int(sum(p.numel() for p in model.parameters()))
            run["models"][mname] = {}
            prob_cal0 = V3.predict_proba(model, torch, cals[cal0])
            q_naive = {a: V3.conformal_qhat(prob_cal0, cals[cal0]["y"], a) for a in args.alphas}
            for en, s in evals.items():
                if mname == "flat" and (s["N"], s["M"]) != model._train_shape:
                    continue
                prob = V3.predict_proba(model, torch, s)
                qs = {f"naive@{a}": q_naive[a] for a in args.alphas}
                cs = cal_for(en)
                if cs is not cals[cal0]:
                    pc = V3.predict_proba(model, torch, cs)
                    for a in args.alphas:
                        qs[f"recal@{a}"] = V3.conformal_qhat(pc, cs["y"], a)
                else:
                    for a in args.alphas:
                        qs[f"recal@{a}"] = q_naive[a]
                run["models"][mname][en] = metrics_ext(s["y"], prob.argmax(1), s["ftype"],
                                                       s["N"], prob, qs)
                saved[(mname, en, si)] = dict(y=s["y"], pred=prob.argmax(1), ftype=s["ftype"],
                                              sev=s["sev"], prob=prob.astype(np.float16))
            if si == 0:
                bench_models = bench_models or {}
                bench_models[mname] = model
        results["runs"].append(run)

    # ---- CPU benchmark (models of the first seed)
    if not args.no_bench and bench_models:
        print("\n  -> CPU benchmark", flush=True)
        info, rows = benchmark(torch, bench_models, cfg, args.layout, args.bench_configs,
                               args.bench_batch_sizes, args.bench_windows)
        results["benchmark"] = {"system": info, "rows": rows}
        with open(f"timing_v4_{tag}.csv", "w") as f:
            keys = list(rows[0].keys())
            f.write(",".join(keys) + "\n")
            for r in rows:
                f.write(",".join("" if r[k] is None else str(r[k]) for k in keys) + "\n")

    # ---- save raw results and predictions
    with open(f"results_v4_{tag}.json", "w") as f:
        json.dump(results, f, indent=1)
    np.savez_compressed(f"predictions_v4_{tag}.npz",
                        **{f"{m}__{e}__seed{k}__{fld}": v
                           for (m, e, k), rec in saved.items() for fld, v in rec.items()})
    write_tables(results, args, tag)
    try:
        make_figures_v4(results, args, tag)
    except Exception as ex:          # never lose a finished run because of a plot
        print("  (figures failed:", ex, ")")
    print(f"\nsaved: results_v4_{tag}.json, tables_v4_{tag}.csv, summary_v4_{tag}.txt, "
          f"predictions_v4_{tag}.npz, gcn_architecture_v4_{tag}.txt"
          + ("" if args.no_bench else f", timing_v4_{tag}.csv"))


# =============================================================================
# Tables and figures
# =============================================================================
def agg(results, model, ev, key):
    vals = [r["models"][model][ev][key] for r in results["runs"]
            if model in r["models"] and ev in r["models"][model]
            and key in r["models"][model][ev]]
    if not vals:
        return None
    a = np.array(vals, dtype=float)
    return a.mean(), a.std(), len(a)


def write_tables(results, args, tag):
    models = [m for m in args.models]
    evs = []
    for r in results["runs"]:
        for m in r["models"].values():
            for e in m:
                if e not in evs:
                    evs.append(e)
    lines, csv = [], ["table,model,eval_set,metric,mean,std,n_seeds"]

    def table(title, keys, ev_list, pct=True):
        lines.append("\n" + "=" * 110)
        lines.append(title)
        lines.append("=" * 110)
        wid = [max(20, len(k) + 2) for k in keys]
        lines.append(f"{'model':<9}{'eval set':<26}" + "".join(f"{k:>{w}}" for k, w in zip(keys, wid)))
        for m in models:
            for ev in ev_list:
                cells, any_ = [], False
                for k, wdt in zip(keys, wid):
                    a = agg(results, m, ev, k)
                    if a is None:
                        cells.append(f"{'-':>{wdt}}")
                        continue
                    any_ = True
                    mu, sd, n = a
                    f = 100 if (pct and not k.startswith("size")) else 1
                    cells.append(f"{mu*f:.2f}±{sd*f:.2f}".rjust(wdt))
                    csv.append(f"{title.split()[0]},{m},{ev},{k},{mu:.5f},{sd:.5f},{n}")
                if any_:
                    lines.append(f"{m:<9}{ev:<26}" + "".join(cells))

    nominal = [e for e in evs if ":" not in e]
    robust = [e for e in evs if ":" in e]
    table("T1 nominal accuracy (%)",
          ["acc", "acc_block", "acc_sensor", "block_vs_sensor", "false_alarm",
           "macro_f1_location", "macro_f1_coarse"], nominal)
    table("T2 nominal accuracy per physical fault type (%; exact location)",
          ["acc_healthy_loc", "acc_isc_loc", "acc_contact_loc", "acc_offset_loc",
           "acc_isc_coarse", "acc_contact_coarse", "acc_offset_coarse"], nominal)
    table("T3 robustness accuracy (%)",
          ["acc", "acc_healthy_loc", "acc_isc_loc", "acc_contact_loc", "acc_offset_loc",
           "false_alarm", "macro_f1_location"], robust)
    for a in args.alphas:
        table(f"T4 conformal (alpha={a}) nominal: coverage (%) / set size",
              [f"cov_recal@{a}", f"size_recal@{a}", f"cov_recal@{a}_isc", f"cov_recal@{a}_contact",
               f"cov_recal@{a}_offset", f"cov_recal@{a}_healthy"], nominal)
        table(f"T5 conformal (alpha={a}) robustness, threshold from nominal calibration",
              [f"cov_recal@{a}", f"size_recal@{a}", f"cov_recal@{a}_isc", f"cov_recal@{a}_contact",
               f"cov_recal@{a}_offset", f"cov_recal@{a}_healthy"], robust)
    lines.append("\nParameters: " + json.dumps(results.get("params", {})))
    lines.append("v3 identity per seed: " + json.dumps([r["v3_identity"] for r in results["runs"]]))
    if "benchmark" in results:
        b = results["benchmark"]
        lines.append("\n" + "=" * 110 + "\nT6 CPU benchmark  " + json.dumps(b["system"]))
        lines.append(f"{'model':<9}{'config':<8}{'thr':>4}{'bs':>5}{'ms/batch':>11}{'p95':>9}"
                     f"{'ms/window':>11}{'prep ms/win(batch|single)':>27}{'param MB':>10}"
                     f"{'act MB':>8}{'RSS MB':>9}{'dRSS MB':>9}")
        for r in b["rows"]:
            rss = "-" if r["process_rss_MB"] is None else f"{r['process_rss_MB']:.0f}"
            drss = "-" if r["rss_increase_during_inference_MB"] is None else \
                f"{r['rss_increase_during_inference_MB']:.1f}"
            lines.append(f"{r['model']:<9}{r['config']:<8}{r['threads']:>4}{r['batch_size']:>5}"
                         f"{r['latency_ms_per_batch_median']:>11.2f}{r['latency_ms_per_batch_p95']:>9.2f}"
                         f"{r['latency_ms_per_window']:>11.3f}"
                         f"{r['preprocessing_ms_per_window_batched']:>14.3f} | "
                         f"{r['preprocessing_ms_per_window_single']:<9.3f}"
                         f"{r['parameter_memory_MB']:>10.3f}{r['activation_sum_MB_bs1']:>8.2f}"
                         f"{rss:>9}{drss:>9}")
    txt = "\n".join(lines)
    print(txt)
    with open(f"summary_v4_{tag}.txt", "w") as f:
        f.write(txt + "\n")
    with open(f"tables_v4_{tag}.csv", "w") as f:
        f.write("\n".join(csv) + "\n")


def make_figures_v4(results, args, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.grid": True,
                         "grid.alpha": 0.3})
    style = {"rule": ("Rule-based", "#7f7f7f", "...."), "flat": ("Flat MLP", "#9467bd", "xxx"),
             "nodemlp": ("Node-wise MLP", "#1f77b4", "///"), "gcn": ("GCN", "#2ca02c", "\\\\\\"),
             "hetgnn": ("Proposed GNN", "#d62728", "")}
    c = args.robust_configs[0]
    order = [c, f"late_noref:{c}", f"late_ref:{c}", f"early_noref:{c}", f"early_ref:{c}",
             f"noise_x{args.noise_scale:g}:{c}", f"spread_x{args.spread_scale:g}:{c}",
             f"noise_spread_x{args.noise_scale:g}:{c}"]
    labels = ["Nominal", "Late,\nno ref.", "Late,\nhist. ref.", "Early,\nno ref.",
              "Early,\nhist. ref.", f"Noise\nx{args.noise_scale:g}", f"Spread\nx{args.spread_scale:g}",
              "Noise+\nspread"]
    models = [m for m in ["rule", "nodemlp", "gcn", "hetgnn"] if m in args.models]
    for key, ylab, fname in [("acc", "Overall accuracy (%)", "fig_v4_robustness"),
                             ("acc_offset_loc", "Sensor offset localization (%)", "fig_v4_robust_offset"),
                             ("acc_isc_loc", "Short-circuit localization (%)", "fig_v4_robust_isc")]:
        fig, ax = plt.subplots(figsize=(17.5 / 2.54, 6 / 2.54))
        w = 0.8 / len(models)
        for k, m in enumerate(models):
            xs, mu, sd = [], [], []
            for i, ev in enumerate(order):
                a = agg(results, m, ev, key)
                if a:
                    xs.append(i + (k - (len(models) - 1) / 2) * w)
                    mu.append(a[0] * 100)
                    sd.append(a[1] * 100)
            lab, col, hatch = style[m]
            ax.bar(xs, mu, w, yerr=sd, color=col, alpha=0.85, hatch=hatch, ec="k", lw=0.4,
                   capsize=1.5, error_kw={"lw": 0.5}, label=lab)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_ylabel(ylab)
        ax.set_ylim(0, 105)
        ax.legend(ncol=len(models), fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                  frameon=False)
        fig.tight_layout()
        fig.savefig(f"{fname}_{tag}.png", dpi=300)
        fig.savefig(f"{fname}_{tag}.pdf")
        plt.close(fig)
        print(f"  figure -> {fname}_{tag}.png/.pdf")


if __name__ == "__main__":
    main()
