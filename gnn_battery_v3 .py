#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Final experiments (v3)
======================
Topology-agnostic heterogeneous graph learning with conformal localization
sets for cell/sensor fault diagnosis in EV battery packs.

What is new in v3 (w.r.t. v2)
-----------------------------
* Cell OCV-SOC curve and nominal capacity taken from the experimentally
  parameterised LG M50 (NMC811/graphite, 21700) cell of Chen et al. (2020),
  via the PyBaMM "Chen2020" parameter set: a C/50 discharge of the Single
  Particle Model gives a pseudo-OCV curve, cached in ocv_chen2020.csv.
  Synthetic curves remain available (--chemistry nmc_synth / lfp_synth).
* Per-sample predictions are saved (npz) and publication figures are drawn:
    fig_ocv.(png|pdf)             OCV curve used by the simulator
    fig_examples.(png|pdf)        example sensor residuals per fault type
    fig_severity_<cfg>.(png|pdf)  localisation accuracy vs fault severity
    fig_setsize.(png|pdf)         conformal set size per model / config
* Tables are also written to CSV.

Usage (Colab):
    !pip install pybamm            # once, only needed to build the OCV table
    !python gnn_battery_v3.py --quick
    !python gnn_battery_v3.py --seeds 0 1 2
    !python gnn_battery_v3.py --seeds 0 1 2 --layout standard --tag std
"""

import argparse
import json
import math
import re
import time
from dataclasses import dataclass, asdict

import numpy as np

# ----------------------------------------------------------------------------
# 1. Configuration
# ----------------------------------------------------------------------------


@dataclass
class SimConfig:
    dt: float = 1.0               # s, simulation step
    t_window: int = 1800          # s, observation window
    ds: int = 10                  # downsampling factor (block averaging)
    q_nom: float = 5.0            # Ah, overwritten by Chen2020 value
    r0: float = 0.020             # ohm (typical 21700 DCIR)
    r1: float = 0.010             # ohm
    tau1: float = 10.0            # s
    r2: float = 0.015             # ohm
    tau2: float = 200.0           # s
    cap_sigma: float = 0.02       # relative std of capacity
    r_sigma: float = 0.05         # relative std of resistances
    soc_sigma: float = 0.01       # std of initial SOC spread
    v_noise: float = 1.5e-3       # V, voltage sensor noise std
    v_lsb: float = 1.0e-3         # V, ADC quantization step
    i_noise: float = 0.02         # A, current sensor noise std
    i_bias_max: float = 0.05      # A, current sensor bias range
    # fault severity ranges
    r_isc_min: float = 5.0        # ohm (log-uniform)
    r_isc_max: float = 100.0
    dr_contact_min: float = 2e-3  # ohm
    dr_contact_max: float = 10e-3
    offset_min: float = 5e-3      # V (sign random)
    offset_max: float = 20e-3
    onset_min: float = 0.2        # fault onset as fraction of window
    onset_max: float = 0.6
    chemistry: str = "chen2020"   # "chen2020", "nmc_synth", "lfp_synth"


# ----------------------------------------------------------------------------
# 2. Cell / pack physics
# ----------------------------------------------------------------------------


_OCV_TABLE = {}


def set_ocv_table(soc, v):
    o = np.argsort(soc)
    _OCV_TABLE["soc"] = np.asarray(soc, float)[o]
    _OCV_TABLE["v"] = np.asarray(v, float)[o]


def ocv(soc, chemistry="chen2020"):
    s = np.clip(soc, 0.0, 1.0)
    if chemistry == "chen2020":
        return np.interp(s, _OCV_TABLE["soc"], _OCV_TABLE["v"])
    if chemistry == "nmc_synth":
        return 3.20 + 0.85 * s + 0.15 * s**2 - 0.25 * np.exp(-20.0 * s)
    if chemistry == "lfp_synth":  # flat plateau -> harder diagnosis
        return 3.20 + 0.10 * s + 0.05 * s**2 - 0.30 * np.exp(-25.0 * s) \
            + 0.25 * np.exp(-25.0 * (1.0 - s))
    raise ValueError(chemistry)


def build_chen2020_ocv(path="ocv_chen2020.csv"):
    """Pseudo-OCV of the LG M50 cell (Chen et al., J. Electrochem. Soc.,
    167:080534, 2020) from a C/50 SPM discharge in PyBaMM. Cached as CSV."""
    import os
    if os.path.exists(path):
        arr = np.loadtxt(path, delimiter=",", skiprows=1)
        with open(path) as f:
            q = float(f.readline().split("Q_Ah=")[1])
        print(f"  OCV table loaded from {path} (Q = {q:.3f} Ah)")
        return arr[:, 0], arr[:, 1], q
    try:
        import pybamm
    except ImportError:
        raise SystemExit("PyBaMM is needed once to build the OCV table.\n"
                         "In Colab run:  !pip install pybamm   and re-run.")
    print("  building Chen2020 pseudo-OCV with PyBaMM (C/50 SPM) ...", flush=True)
    pv = pybamm.ParameterValues("Chen2020")
    q = float(pv["Nominal cell capacity [A.h]"])
    pv["Current function [A]"] = q / 50.0
    sim = pybamm.Simulation(pybamm.lithium_ion.SPM(), parameter_values=pv)
    t_eval = np.linspace(0.0, 3600.0 * 50 * 1.3, 8000)
    try:
        sol = sim.solve(t_eval, initial_soc=1.0)
    except TypeError:
        sol = sim.solve(t_eval)
    try:
        V = np.asarray(sol["Voltage [V]"].entries)
    except KeyError:
        V = np.asarray(sol["Terminal voltage [V]"].entries)
    cap = np.asarray(sol["Discharge capacity [A.h]"].entries)
    soc = 1.0 - cap / cap[-1]
    soc, idx = np.unique(np.round(soc, 5), return_index=True)
    V = V[idx]
    with open(path, "w") as f:
        f.write(f"# soc,ocv  source=PyBaMM Chen2020 SPM C/50  Q_Ah={q}\n")
        for a_, b_ in zip(soc, V):
            f.write(f"{a_:.6f},{b_:.6f}\n")
    print(f"  OCV table saved to {path} ({len(soc)} points, "
          f"{V.min():.3f}-{V.max():.3f} V, Q = {q:.3f} Ah)")
    return soc, V, q


def current_profile(rng, n, t_len, q_nom, dt=1.0):
    """Piecewise-constant mixed profile: rest / discharge / regen-charge.
    Positive current = discharge. Returns array [n, t_len] in A."""
    I = np.zeros((n, t_len))
    for k in range(n):
        t = 0
        while t < t_len:
            dur = int(rng.uniform(20, 200) / dt)
            u = rng.random()
            if u < 0.30:
                val = 0.0
            elif u < 0.80:
                val = rng.uniform(0.2, 2.0) * q_nom
            else:
                val = -rng.uniform(0.2, 1.0) * q_nom
            I[k, t:t + dur] = val
            t += dur
    return I


def build_layout(n_blocks, layout):
    """Return measurement matrix H [M, N] (sensor j measures sum of blocks)."""
    N = n_blocks
    if layout == "interleaved":
        M = N + 1
        H = np.zeros((M, N))
        H[0, 0] = 1
        for j in range(1, N):
            H[j, j - 1] = 1
            H[j, j] = 1
        H[N, N - 1] = 1
    elif layout == "standard":
        H = np.eye(N)
    else:
        raise ValueError(layout)
    return H


def simulate(n_samples, n_blocks, n_par, layout, cfg: SimConfig, rng,
             chunk=1000):
    """Simulate n_samples packs (N blocks in series, each block n_par cells
    in parallel). Returns dict with sensor measurements, current, labels."""
    H = build_layout(n_blocks, layout)
    M = H.shape[0]
    T = cfg.t_window
    Td = T // cfg.ds
    meas_all = np.zeros((n_samples, M, Td), dtype=np.float32)
    cur_all = np.zeros((n_samples, Td), dtype=np.float32)
    label_all = np.zeros(n_samples, dtype=np.int64)
    ftype_all = np.zeros(n_samples, dtype=np.int64)   # 0 h,1 isc,2 contact,3 offset
    sev_all = np.zeros(n_samples, dtype=np.float32)

    for c0 in range(0, n_samples, chunk):
        B = min(chunk, n_samples - c0)
        N, P = n_blocks, n_par
        # --- parameters with spread -----------------------------------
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

        # --- fault assignment -----------------------------------------
        ftype = rng.choice(4, size=B, p=[0.25, 0.25, 0.25, 0.25])
        fblock = rng.integers(0, N, size=B)
        fcell = rng.integers(0, P, size=B)
        fsensor = rng.integers(0, M, size=B)
        onset = (rng.uniform(cfg.onset_min, cfg.onset_max, B) * T).astype(int)
        r_isc = np.exp(rng.uniform(np.log(cfg.r_isc_min),
                                   np.log(cfg.r_isc_max), B))
        dr = rng.uniform(cfg.dr_contact_min, cfg.dr_contact_max, B)
        off = rng.uniform(cfg.offset_min, cfg.offset_max, B) \
            * rng.choice([-1, 1], B)
        bidx = np.arange(B)

        I_pack = current_profile(rng, B, T, cfg.q_nom, cfg.dt)
        i_bias = rng.uniform(-cfg.i_bias_max, cfg.i_bias_max, (B, 1))

        Vb_raw = np.zeros((B, N, T))
        for t in range(T):
            I = I_pack[:, t]                                    # [B]
            E = ocv(soc, cfg.chemistry) - v1 - v2               # [B,N,P]
            g = 1.0 / R0
            # closed-form parallel current sharing
            V = ((E * g).sum(-1) - I[:, None]) / g.sum(-1)      # [B,N]
            Ik = (E - V[..., None]) * g                         # [B,N,P]
            # internal short circuit leakage (does not pass terminals)
            i_int = Ik.copy()
            act = (ftype == 1) & (t >= onset)
            if act.any():
                bb = bidx[act]
                i_int[bb, fblock[act], fcell[act]] += \
                    ocv(soc[bb, fblock[act], fcell[act]], cfg.chemistry) \
                    / r_isc[act]
            # contact resistance inside the sensing span of the block
            Vm = V.copy()
            act = (ftype == 2) & (t >= onset)
            if act.any():
                Vm[bidx[act], fblock[act]] -= dr[act] * I[act]
            Vb_raw[:, :, t] = Vm
            # state update (RC branches + coulomb counting)
            v1 = a1 * v1 + R1 * (1 - a1) * i_int
            v2 = a2 * v2 + R2 * (1 - a2) * i_int
            soc = soc - i_int * cfg.dt / (3600.0 * Q)

        # --- measurement chain ----------------------------------------
        Y = np.einsum("mn,bnt->bmt", H, Vb_raw)
        tt = np.arange(T)[None, :]
        act = ftype == 3
        if act.any():
            step = (tt >= onset[act, None]).astype(float) * off[act, None]
            Y[bidx[act], fsensor[act], :] += step
        Y += cfg.v_noise * rng.standard_normal(Y.shape)
        Y = np.round(Y / cfg.v_lsb) * cfg.v_lsb
        I_meas = I_pack + i_bias + cfg.i_noise * rng.standard_normal(I_pack.shape)

        # block-average downsampling
        Yd = Y[:, :, :Td * cfg.ds].reshape(B, M, Td, cfg.ds).mean(-1)
        Id = I_meas[:, :Td * cfg.ds].reshape(B, Td, cfg.ds).mean(-1)

        # labels: 0 healthy, 1..N blocks, N+1..N+M sensors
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

    return dict(meas=meas_all, cur=cur_all, label=label_all, ftype=ftype_all,
                sev=sev_all, H=H, N=n_blocks, M=M, P=n_par, layout=layout)


# ----------------------------------------------------------------------------
# 3. Features and graph
# ----------------------------------------------------------------------------


def sensor_features(d, q_nom, base_frac=0.2):
    """Sensor features [S, M, 4, T] (units of 10 mV, current / Q_nom):
        0 per-block residual r = y/m - median over sensors
        1 baseline-removed residual (minus mean of the clean first 20 %)
        2 current-compensated residual r - (a + b*I), (a, b) fitted on the
          clean first 20 %  (removes ohmic spread of healthy cells)
        3 pack current"""
    meas, cur, H = d["meas"], d["cur"], d["H"]
    S, M, T = meas.shape
    m = H.sum(1)
    per_blk = meas / m[None, :, None]
    r = (per_blk - np.median(per_blk, axis=1, keepdims=True)) * 100.0
    nb = max(2, int(base_frac * T))
    r0 = r - r[:, :, :nb].mean(-1, keepdims=True)
    i = np.broadcast_to(cur[:, None, :] / q_nom, (S, M, T))
    X0 = np.stack([np.ones_like(i[..., :nb]), i[..., :nb]], -1)
    G = np.einsum("smtk,smtl->smkl", X0, X0) + 1e-3 * np.eye(2)
    rhs = np.einsum("smtk,smt->smk", X0, r[..., :nb])[..., None]
    coef = np.linalg.solve(G, rhs)[..., 0]
    e = r - (coef[..., 0:1] + coef[..., 1:2] * i)
    return np.stack([r, r0, e, i], axis=2).astype(np.float32)


def graph_info(H):
    """Row-normalised typed adjacencies + left/right incident sensor of each
    block (used to build block features on the fly)."""
    M, N = H.shape
    A_bb = np.zeros((N, N))
    for b in range(N - 1):
        A_bb[b, b + 1] = A_bb[b + 1, b] = 1

    def rn(A):
        s = A.sum(1, keepdims=True)
        s[s == 0] = 1
        return (A / s).astype(np.float32)

    left = np.array([np.where(H[:, b] > 0)[0][0] for b in range(N)])
    right = np.array([np.where(H[:, b] > 0)[0][-1] for b in range(N)])
    return dict(A_bs=rn(H.T), A_sb=rn(H), A_bb=rn(A_bb),
                left=left.astype(np.int64), right=right.astype(np.int64))


def parse_cfg(s, default_layout):
    m = re.fullmatch(r"(\d+)S(\d+)P(?::(\w+))?", s)
    if not m:
        raise ValueError(f"bad configuration string: {s}")
    return int(m.group(1)), int(m.group(2)), (m.group(3) or default_layout)


def make_set(name, n, layout_default, cfg, rng):
    N, P, layout = parse_cfg(name, layout_default)
    d = simulate(n, N, P, layout, cfg, rng)
    return dict(name=name, N=N, M=d["M"], P=P, layout=layout, H=d["H"],
                Xs=sensor_features(d, cfg.q_nom), y=d["label"], ftype=d["ftype"],
                sev=d["sev"], g=graph_info(d["H"]))


# ----------------------------------------------------------------------------
# 4. Rule-based interleaved baseline
# ----------------------------------------------------------------------------


def rule_scores(Xs, H):
    S, M, _, T = Xs.shape
    N = H.shape[1]
    a = np.sqrt((Xs[:, :, 2, T // 2:] ** 2).mean(-1))
    a = a / (np.median(a, 1, keepdims=True) + 1e-6)
    blk = np.zeros((S, N))
    for b in range(N):
        blk[:, b] = a[:, H[:, b] > 0].min(1)
    sen = np.zeros((S, M))
    for j in range(M):
        nbr = [k for k in (j - 1, j + 1) if 0 <= k < M]
        sen[:, j] = a[:, j] - a[:, nbr].max(1)
    return a.max(1), np.concatenate([blk, sen], 1)


def rule_predict(Xs, H, tau):
    amax, sc = rule_scores(Xs, H)
    pred = 1 + sc.argmax(1)
    pred[amax < tau] = 0
    return pred


def rule_fit_tau(Xs, H, y):
    amax, _ = rule_scores(Xs, H)
    cands = np.quantile(amax, np.linspace(0.01, 0.6, 60))
    accs = [(rule_predict(Xs, H, t) == y).mean() for t in cands]
    return cands[int(np.argmax(accs))]


# ----------------------------------------------------------------------------
# 5. Metrics and conformal prediction
# ----------------------------------------------------------------------------


def metrics(y, p, N):
    def kind(z):
        return np.where(z == 0, 0, np.where(z <= N, 1, 2))
    ky, kp = kind(y), kind(p)
    out = {"acc": float((y == p).mean())}
    for name, k in (("healthy", 0), ("block", 1), ("sensor", 2)):
        msk = ky == k
        out[f"acc_{name}"] = float((y[msk] == p[msk]).mean()) if msk.any() else float("nan")
    msk = ky > 0
    out["cell_vs_sensor"] = float((ky[msk] == kp[msk]).mean())
    out["false_alarm"] = float((kp[ky == 0] > 0).mean())
    return out


def conformal_qhat(prob, y, alpha):
    """Split conformal, LAC score s = 1 - p_true. Returns threshold q."""
    s = 1.0 - prob[np.arange(len(y)), y]
    n = len(s)
    level = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(s, level, method="higher"))


def conformal_eval(prob, y, q):
    sets = prob >= 1.0 - q
    cov = float(sets[np.arange(len(y)), y].mean())
    size = float(sets.sum(1).mean())
    return cov, size


# ----------------------------------------------------------------------------
# 6. Neural models (plain PyTorch)
# ----------------------------------------------------------------------------


def build_models(torch, nn, d=64, drop=0.1):

    class TempEnc(nn.Module):
        def __init__(self, cin):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(cin, 32, 7, stride=2, padding=3), nn.ReLU(),
                nn.Conv1d(32, 64, 5, stride=2, padding=2), nn.ReLU(),
                nn.Conv1d(64, 64, 5, stride=2, padding=2), nn.ReLU())
            self.proj = nn.Linear(128, d)

        def forward(self, x):                       # [B, V, C, T]
            B, V, C, T = x.shape
            h = self.net(x.reshape(B * V, C, T))
            h = torch.cat([h.mean(-1), h.amax(-1)], -1)
            return self.proj(h).reshape(B, V, -1)

    def block_inputs(xs, g):
        """[B, N, 7, T] = residual channels of left & right sensor + current."""
        L, R = g["left"], g["right"]
        return torch.cat([xs[:, L, :3], xs[:, R, :3], xs[:, L, 3:4]], 2)

    class HetLayer(nn.Module):
        def __init__(self, isolated):
            super().__init__()
            self.isolated = isolated
            self.wb, self.ws = nn.Linear(d, d), nn.Linear(d, d)
            self.w_bs = nn.Linear(d, d, bias=False)
            self.w_sb = nn.Linear(d, d, bias=False)
            self.w_bb = nn.Linear(d, d, bias=False)
            self.nb, self.ns = nn.LayerNorm(d), nn.LayerNorm(d)
            self.drop = nn.Dropout(drop)

        def forward(self, hb, hs, g):
            if self.isolated:   # same parameters, neighbours replaced by self
                agg_bs, agg_bb, agg_sb = hb, hb, hs
            else:
                agg_bs, agg_bb, agg_sb = g["A_bs"] @ hs, g["A_bb"] @ hb, g["A_sb"] @ hb
            mb = self.wb(hb) + self.w_bs(agg_bs) + self.w_bb(agg_bb)
            ms = self.ws(hs) + self.w_sb(agg_sb)
            return (self.nb(hb + self.drop(torch.relu(mb))),
                    self.ns(hs + self.drop(torch.relu(ms))))

    class GraphNet(nn.Module):
        """isolated=False -> HETGNN; isolated=True -> parameter-matched NODEMLP."""
        def __init__(self, isolated=False, layers=3):
            super().__init__()
            self.enc_s, self.enc_b = TempEnc(4), TempEnc(7)
            self.layers = nn.ModuleList(HetLayer(isolated) for _ in range(layers))

            def head(i):
                return nn.Sequential(nn.Linear(i, d), nn.ReLU(), nn.Dropout(drop),
                                     nn.Linear(d, 1))
            self.head_b, self.head_s, self.head_h = head(d), head(d), head(2 * d)

        def forward(self, xs, g):
            hs = self.enc_s(xs)
            hb = self.enc_b(block_inputs(xs, g))
            for L in self.layers:
                hb, hs = L(hb, hs, g)
            allh = torch.cat([hb, hs], 1)
            pooled = torch.cat([allh.mean(1), allh.amax(1)], -1)
            return torch.cat([self.head_h(pooled), self.head_b(hb).squeeze(-1),
                              self.head_s(hs).squeeze(-1)], 1)

    class Flat(nn.Module):
        """Concatenated sensor embeddings -> MLP. Fixed size: not transferable."""
        def __init__(self, M, N):
            super().__init__()
            self.M = M
            self.enc_s = TempEnc(4)
            self.mlp = nn.Sequential(nn.Linear(M * d, 256), nn.ReLU(),
                                     nn.Dropout(drop), nn.Linear(256, 1 + N + M))

        def forward(self, xs, g):
            return self.mlp(self.enc_s(xs).flatten(1))

    return GraphNet, Flat


def to_dev_graph(g, torch, dev):
    return {k: torch.from_numpy(v).to(dev) for k, v in g.items()}


def train_model(model, torch, train_sets, val_sets, args, seed):
    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    lossf = torch.nn.CrossEntropyLoss()
    tr = [(torch.from_numpy(s["Xs"]), torch.from_numpy(s["y"]),
           to_dev_graph(s["g"], torch, dev)) for s in train_sets]

    best, best_state, bad = -1.0, None, 0
    for ep in range(args.epochs):
        model.train()
        batches = []
        for k, (X, y, g) in enumerate(tr):
            perm = torch.randperm(len(X))
            batches += [(k, perm[i:i + args.bs]) for i in range(0, len(X), args.bs)]
        order = torch.randperm(len(batches)).tolist()
        tot, cnt = 0.0, 0
        for bi in order:
            k, idx = batches[bi]
            X, y, g = tr[k]
            loss = lossf(model(X[idx].to(dev), g), y[idx].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
            cnt += len(idx)
        sched.step()
        acc = np.mean([(predict_proba(model, torch, s).argmax(1) == s["y"]).mean()
                       for s in val_sets])
        print(f"      ep {ep+1:3d}  loss {tot/cnt:.4f}  val_acc {acc:.4f}", flush=True)
        if acc > best:
            best, bad = acc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    return model


def predict_proba(model, torch, s):
    dev = next(model.parameters()).device
    model.eval()
    g = to_dev_graph(s["g"], torch, dev)
    X = torch.from_numpy(s["Xs"])
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            out.append(torch.softmax(model(X[i:i + 256].to(dev), g), 1).cpu())
    return torch.cat(out).numpy()


# ----------------------------------------------------------------------------
# 7. Main
# ----------------------------------------------------------------------------


# ----------------------------------------------------------------------------
# 8. Publication figures
# ----------------------------------------------------------------------------

MODEL_STYLE = {"rule": ("Rule (interleaved logic)", "#9e9e9e", ":"),
               "flat": ("Flat MLP", "#8c6bb1", "-."),
               "nodemlp": ("Node-MLP (no message passing)", "#2b8cbe", "--"),
               "hetgnn": ("HetGNN (proposed)", "#d7301f", "-")}
FT_NAME = {1: "Internal short circuit", 2: "Contact resistance", 3: "Sensor offset"}
FT_X = {1: r"$R_\mathrm{ISC}$ [$\Omega$]", 2: r"$\Delta R_\mathrm{c}$ [m$\Omega$]",
        3: r"$|V_\mathrm{off}|$ [mV]"}


def _savefig(fig, name):
    fig.savefig(name + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(name + ".pdf", bbox_inches="tight")
    print(f"  figure -> {name}.png/.pdf")


def make_figures(saved, results, examples, args, cfg, tag, fig_cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "font.family": "serif",
                         "axes.grid": True, "grid.alpha": 0.3})

    # (1) OCV curve
    s = np.linspace(0, 1, 400)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.plot(s * 100, ocv(s, cfg.chemistry), color="k", lw=1.2)
    ax.set_xlabel("SOC [%]")
    ax.set_ylabel("OCV [V]")
    ax.set_title({"chen2020": "LG M50 pseudo-OCV (Chen et al., 2020)"}
                 .get(cfg.chemistry, cfg.chemistry), fontsize=8)
    _savefig(fig, f"fig_ocv_{tag}")
    plt.close(fig)

    # (2) example current-compensated residuals per fault type
    if examples is not None:
        Xs, y, ft, N = examples["Xs"], examples["y"], examples["ftype"], examples["N"]
        T = Xs.shape[-1]
        t = np.arange(T) * cfg.ds / 60.0
        fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.4), sharex=True)
        titles = {0: "Healthy", 1: "Internal short circuit", 2: "Contact resistance",
                  3: "Voltage sensor offset"}
        for k, ax in zip(range(4), axes.ravel()):
            idx = np.where(ft == k)[0]
            if len(idx) == 0:
                continue
            i = idx[0]
            lab = y[i]
            if lab == 0:
                hot = []
            elif lab <= N:
                b = lab - 1
                hot = list(np.where(examples["H"][:, b] > 0)[0])
            else:
                hot = [lab - 1 - N]
            for j in range(Xs.shape[1]):
                if j in hot:
                    continue
                ax.plot(t, Xs[i, j, 2] * 10, color="0.7", lw=0.6)
            for j in hot:
                ax.plot(t, Xs[i, j, 2] * 10, lw=1.2, label=f"sensor {j}")
            ax.set_title(titles[k], fontsize=9)
            if hot:
                ax.legend(fontsize=7, loc="upper left")
        for ax in axes[1]:
            ax.set_xlabel("time [min]")
        for ax in axes[:, 0]:
            ax.set_ylabel("compensated residual [mV]")
        fig.tight_layout()
        _savefig(fig, f"fig_examples_{tag}")
        plt.close(fig)

    # (3) localisation accuracy vs severity on fig_cfg
    models = [m for m in ["rule", "nodemlp", "hetgnn"] if (m, fig_cfg) in saved]
    if models:
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
        for ax, f_t in zip(axes, (1, 2, 3)):
            for m in models:
                recs = saved[(m, fig_cfg)]
                y = np.concatenate([r["y"] for r in recs])
                p = np.concatenate([r["pred"] for r in recs])
                ft = np.concatenate([r["ftype"] for r in recs])
                sv = np.concatenate([r["sev"] for r in recs])
                msk = ft == f_t
                if msk.sum() < 20:
                    continue
                if f_t == 1:
                    edges = np.geomspace(cfg.r_isc_min, cfg.r_isc_max, 7)
                else:
                    edges = np.linspace(sv[msk].min(), sv[msk].max() + 1e-9, 7)
                cen, acc = [], []
                for lo, hi in zip(edges[:-1], edges[1:]):
                    mm = msk & (sv >= lo) & (sv < hi)
                    if mm.sum() >= 5:
                        cen.append(np.sqrt(lo * hi) if f_t == 1 else (lo + hi) / 2)
                        acc.append((y[mm] == p[mm]).mean())
                name, col, ls = MODEL_STYLE[m]
                ax.plot(cen, acc, ls, color=col, marker="o", ms=3, lw=1.2, label=name)
            if f_t == 1:
                ax.set_xscale("log")
                ax.set_xticks([5, 10, 20, 50, 100])
                ax.set_xticklabels(["5", "10", "20", "50", "100"])
                ax.minorticks_off()
            ax.set_ylim(0, 1.02)
            ax.set_xlabel(FT_X[f_t])
            ax.set_title(FT_NAME[f_t], fontsize=9)
        axes[0].set_ylabel("localisation accuracy")
        axes[-1].legend(fontsize=6.5, loc="lower right")
        fig.tight_layout()
        _savefig(fig, f"fig_severity_{fig_cfg}_{tag}")
        plt.close(fig)

    # (4) conformal set size (alpha = first alpha) per model and test config
    a = args.alphas[0]
    models = [m for m in ["flat", "nodemlp", "hetgnn"]
              if any(m in r["models"] for r in results["runs"])]
    if models:
        fig, ax = plt.subplots(figsize=(7.0, 2.6))
        w = 0.8 / len(models)
        for k, m in enumerate(models):
            means, stds, xs = [], [], []
            for ci, c in enumerate(args.test):
                vals = [r["models"][m]["tests"][c][f"size_recal@{a}"]
                        for r in results["runs"]
                        if m in r["models"] and c in r["models"][m]["tests"]]
                if vals:
                    xs.append(ci + (k - (len(models) - 1) / 2) * w)
                    means.append(np.mean(vals))
                    stds.append(np.std(vals))
            name, col, _ = MODEL_STYLE[m]
            ax.bar(xs, means, w, yerr=stds, color=col, alpha=0.85, label=name,
                   capsize=2)
        ax.set_xticks(range(len(args.test)))
        ax.set_xticklabels(args.test)
        ax.set_ylabel(f"mean set size ({int((1-a)*100)}% coverage)")
        ax.axhline(1.0, color="k", lw=0.6, ls=":")
        ax.legend(fontsize=7, ncol=3, loc="lower center",
                  bbox_to_anchor=(0.5, 1.0), frameon=False)
        fig.tight_layout()
        _savefig(fig, f"fig_setsize_{tag}")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["12S1P"])
    ap.add_argument("--test", nargs="+",
                    default=["12S1P", "16S1P", "24S1P", "12S2P", "16S2P"])
    ap.add_argument("--layout", default="interleaved",
                    choices=["interleaved", "standard"])
    ap.add_argument("--chemistry", default="chen2020",
                    choices=["chen2020", "nmc_synth", "lfp_synth"])
    ap.add_argument("--n_train", type=int, default=8000, help="per train config")
    ap.add_argument("--n_val", type=int, default=2000, help="per train config")
    ap.add_argument("--n_cal", type=int, default=2000, help="per config")
    ap.add_argument("--n_test", type=int, default=3000, help="per config")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.1, 0.05])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--models", nargs="+",
                    default=["rule", "flat", "nodemlp", "hetgnn"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tag", default="int", help="suffix for output files")
    ap.add_argument("--fig_cfg", default=None,
                    help="test config for severity figure (default: first train config)")
    args = ap.parse_args()
    if args.quick:
        args.n_train, args.n_val, args.n_cal, args.n_test, args.epochs = 600, 200, 300, 300, 3

    cfg = SimConfig(chemistry=args.chemistry)
    if args.chemistry == "chen2020":
        soc_t, v_t, q = build_chen2020_ocv()
        set_ocv_table(soc_t, v_t)
        cfg.q_nom = q
    tag = args.tag
    fig_cfg = args.fig_cfg or args.train[0]
    saved = {}            # (model, cfg) -> list of dicts with y, pred, ftype, sev
    examples = None
    results = {"config": asdict(cfg), "args": vars(args), "runs": []}
    cal_name0 = args.train[0]

    for seed in args.seeds:
        print(f"\n=== seed {seed} ===", flush=True)
        rng = np.random.default_rng(1000 + seed)
        t0 = time.time()
        trs = [make_set(c, args.n_train, args.layout, cfg, rng) for c in args.train]
        vas = [make_set(c, args.n_val, args.layout, cfg, rng) for c in args.train]
        cals = {c: make_set(c, args.n_cal, args.layout, cfg, rng) for c in args.test}
        if cal_name0 not in cals:
            cals[cal_name0] = make_set(cal_name0, args.n_cal, args.layout, cfg, rng)
        tes = {c: make_set(c, args.n_test, args.layout, cfg, rng) for c in args.test}
        print(f"  data generated in {time.time()-t0:.1f}s", flush=True)
        if examples is None:
            examples = tes[args.train[0]] if args.train[0] in tes else trs[0]
        run = {"seed": seed, "models": {}}

        if "rule" in args.models:
            tau = rule_fit_tau(vas[0]["Xs"], vas[0]["H"], vas[0]["y"])
            run["models"]["rule"] = {"params": 1, "tests": {}}
            for c, s in tes.items():
                p = rule_predict(s["Xs"], s["H"], tau)
                run["models"]["rule"]["tests"][c] = metrics(s["y"], p, s["N"])
                saved.setdefault(("rule", c), []).append(
                    dict(y=s["y"], pred=p, ftype=s["ftype"], sev=s["sev"], N=s["N"]))

        neural = [m for m in args.models if m != "rule"]
        if neural:
            import torch
            import torch.nn as nn
            GraphNet, Flat = build_models(torch, nn, drop=args.dropout)
            for mname in neural:
                print(f"  -> training {mname}", flush=True)
                if mname == "hetgnn":
                    model = GraphNet(isolated=False)
                elif mname == "nodemlp":
                    model = GraphNet(isolated=True)
                elif mname == "flat":
                    if len(args.train) > 1:
                        print("     (flat skipped: needs a single train config)")
                        continue
                    model = Flat(trs[0]["M"], trs[0]["N"])
                else:
                    raise ValueError(mname)
                model = train_model(model, torch, trs, vas, args, seed)
                npar = sum(p.numel() for p in model.parameters())
                entry = {"params": npar, "tests": {}}
                ok = (lambda s: (s["N"], s["M"]) == (trs[0]["N"], trs[0]["M"])) \
                    if mname == "flat" else (lambda s: True)
                prob_cal0 = predict_proba(model, torch, cals[cal_name0])
                for c, s in tes.items():
                    if not ok(s):
                        continue
                    prob = predict_proba(model, torch, s)
                    m = metrics(s["y"], prob.argmax(1), s["N"])
                    prob_cal = predict_proba(model, torch, cals[c])
                    for a in args.alphas:
                        q_naive = conformal_qhat(prob_cal0, cals[cal_name0]["y"], a)
                        q_recal = conformal_qhat(prob_cal, cals[c]["y"], a)
                        m[f"cov_naive@{a}"], m[f"size_naive@{a}"] = conformal_eval(prob, s["y"], q_naive)
                        m[f"cov_recal@{a}"], m[f"size_recal@{a}"] = conformal_eval(prob, s["y"], q_recal)
                    entry["tests"][c] = m
                    saved.setdefault((mname, c), []).append(
                        dict(y=s["y"], pred=prob.argmax(1), ftype=s["ftype"],
                             sev=s["sev"], N=s["N"]))
                run["models"][mname] = entry
        results["runs"].append(run)

    # ---- summary tables ------------------------------------------------------
    csv_rows = []

    def table(keys, title):
        print("\n" + "=" * (26 + 17 * len(keys)))
        print(title)
        print("=" * (26 + 17 * len(keys)))
        print(f"{'model':<9}{'test':<10}{'params':>7} " + "".join(f"{k:>17}" for k in keys))
        for mname in args.models:
            for c in args.test:
                vals = [r["models"][mname]["tests"][c] for r in results["runs"]
                        if mname in r["models"] and c in r["models"][mname]["tests"]]
                vals = [v for v in vals if all(k in v for k in keys)]
                if not vals:
                    continue
                npar = results["runs"][0]["models"][mname]["params"]
                cells = []
                for k in keys:
                    arr = np.array([v[k] for v in vals])
                    cells.append(f"{arr.mean():.3f}±{arr.std():.3f}" if len(arr) > 1
                                 else f"{arr.mean():.3f}")
                print(f"{mname:<9}{c:<10}{npar:>7} " + "".join(f"{x:>17}" for x in cells))
                for k in keys:
                    arr = np.array([v[k] for v in vals])
                    csv_rows.append((title.split("|")[0].strip()[:7], mname, c, k,
                                     arr.mean(), arr.std(), len(arr)))

    hdr = (f"layout={args.layout}  train={args.train}  chemistry={args.chemistry}"
           f"  seeds={args.seeds}")
    table(["acc", "acc_healthy", "acc_block", "acc_sensor", "cell_vs_sensor",
           "false_alarm"], "TABLE A  accuracy   | " + hdr)
    for a in args.alphas:
        table([f"cov_naive@{a}", f"size_naive@{a}", f"cov_recal@{a}",
               f"size_recal@{a}"],
              f"TABLE B  conformal sets, target coverage {1-a:.2f}  "
              f"(naive = calibrated on {cal_name0}; recal = simulated "
              f"calibration on target config)")
    out_json = f"results_v3_{tag}.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    with open(f"tables_v3_{tag}.csv", "w") as f:
        f.write("table,model,test,metric,mean,std,n_seeds\n")
        for r in csv_rows:
            f.write(f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]:.4f},{r[5]:.4f},{r[6]}\n")
    np.savez_compressed(
        f"predictions_v3_{tag}.npz",
        **{f"{m}__{c}__seed{k}__{field}": rec[field]
           for (m, c), lst in saved.items() for k, rec in enumerate(lst)
           for field in ("y", "pred", "ftype", "sev")})
    print(f"\nsaved -> {out_json}, tables_v3_{tag}.csv, predictions_v3_{tag}.npz")

    try:
        make_figures(saved, results, examples, args, cfg, tag, fig_cfg)
    except Exception as e:      # figures must never kill a long run
        print(f"  (figure generation failed: {e})")

if __name__ == "__main__":
    main()
