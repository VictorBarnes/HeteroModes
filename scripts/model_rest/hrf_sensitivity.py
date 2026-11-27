"""Sensitivity of edge and node FC fits to Balloon-Windkessel parameters (macaque, marmoset).

For both the homogeneous model and the best heterogeneous model, neural activity is simulated once
per run with the fitted wave parameters, then passed through the balloon model under each HRF
setting.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import zscore

from heteromodes.restingstate import analyze_bold, evaluate_model
from heteromodes.utils import get_project_root, load_hmap
from neuromodes.eigen import EigenSolver
from neuromodes.stats import zscorew, sigmoid_rescale

PROJ_DIR = Path(get_project_root())
METRICS = ["edge_fc_corr", "node_fc_corr"]
METRIC_LABELS = dict(edge_fc_corr=r"$r_\text{edge}$", node_fc_corr=r"$r_\text{node}$")
TSTEADY = 550
BAND_FREQ = (0.04, 0.07)  # unused by edge/node FC but required by analyze_bold
BALLOON_DEFAULTS = dict(kappa=0.65, tau=0.98, alpha=0.32, rho=0.34, gamma_h=0.41)
SPECIES_CFG = {
    "macaque": dict(nt_emp=500, dt_emp=2.6, dt_model=0.1, data_desc="macaque-awake_nsubj-10"),
    "marmoset": dict(nt_emp=510, dt_emp=2.0, dt_model=0.1, data_desc="mbm-v4_nsubj-39"),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--species", choices=list(SPECIES_CFG), required=True)
    p.add_argument("--id", type=int, required=True, help="Run ID of the fitted models")
    p.add_argument("--hmap_label", required=True, help="Heterogeneity map of the best model")
    p.add_argument("--params", nargs="+", default=["tau", "kappa", "gamma_h"])
    p.add_argument("--multipliers", type=float, nargs="+", default=[0.5, 0.75, 1.0, 1.5, 2.0])
    p.add_argument("--density", default="4k")
    p.add_argument("--n_modes", type=int, default=500)
    p.add_argument("--n_runs", type=int, default=10)
    p.add_argument("--noise_seed", type=int, default=0)
    return p.parse_args()


def load_best_params(path):
    """Read r, gamma, and alpha from best_model.h5, looking in attrs, datasets, and 'params'."""
    def get(f, key):
        if key in f.attrs:
            return float(f.attrs[key])
        if key in f:
            return float(f[key][()])
        if "params" in f:
            if key in f["params"].attrs:
                return float(f["params"].attrs[key])
            if key in f["params"]:
                return float(f["params"][key][()])
        return None

    with h5py.File(path, "r") as f:
        params = {k: get(f, k) for k in ("alpha", "r", "gamma")}
        if params["r"] is None:
            raise KeyError(f"Could not find 'r' in {path}. Keys found {list(f.keys())}, "
                           f"attrs {list(f.attrs.keys())}")
    if params["gamma"] is None:
        params["gamma"] = 116.0
    return params


def build_configs(params, multipliers):
    """Return a list of (label, param, multiplier, balloon kwargs), skipping invalid settings."""
    configs = []
    for param in params:
        configs.append((f"{param}_x1.0", param, 1.0, {param: BALLOON_DEFAULTS[param]}))
        for m in multipliers:
            if m == 1.0:
                continue
            kw = dict(BALLOON_DEFAULTS)
            kw[param] = BALLOON_DEFAULTS[param] * m
            # Linearized flow response needs gamma_h - kappa^2/4 > 0, otherwise w_f is NaN
            if kw["gamma_h"] - kw["kappa"] ** 2 / 4 <= 0:
                print(f"Skipping {param} x{m} (gamma_h - kappa^2/4 <= 0)")
                continue
            configs.append((f"{param}_x{m}", param, m, {param: kw[param]}))
    return configs


def build_solver(surf, medmask, n_modes, hetero=None, alpha=None):
    solver = EigenSolver(geometry=surf, mask=medmask)
    kwargs = {}
    if hetero is not None:
        kwargs["hetero"] = sigmoid_rescale(
            zscorew(hetero[medmask], mass=solver.mass,),
            lower=0, upper=2, steepness=alpha
        )
    solver.solve(n_modes=n_modes, seed=365, **kwargs)
    return solver


def main():
    args = parse_args()
    cfg = SPECIES_CFG[args.species]
    ds = round(cfg["dt_emp"] / cfg["dt_model"])
    nt_model = cfg["nt_emp"] * ds + TSTEADY

    out_dir = PROJ_DIR / "results" / "hrf_sensitivity" / args.species / f"id-{args.id}" / args.hmap_label
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = PROJ_DIR / "results" / "model_rest" / "_cache_ext_input"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["CACHE_DIR"] = str(cache_dir)

    # Surface and mask
    emp_dir = PROJ_DIR / "data" / "empirical" / args.species
    space_desc = f"space-fsLR_den-{args.density}"
    surf = str(emp_dir / f"{space_desc}_hemi-L_desc-midthickness.surf.gii")
    medmask = nib.load(
        str(emp_dir / f"{space_desc}_hemi-L_desc-nomedialwall.func.gii")
    ).darrays[0].data.astype(bool)
    n_verts = int(medmask.sum())

    # Empirical FC
    if args.species == "macaque":
        fc_file = emp_dir / f"{cfg['data_desc']}_desc-fc_{space_desc}_hemi-L_nt-{cfg['nt_emp']}.h5"
    else:
        fc_file = emp_dir / f"{cfg['data_desc']}_desc-fc-group_{space_desc}_hemi-L_nt-{cfg['nt_emp']}.h5"

    with h5py.File(fc_file, "r") as f:
        emp = {"fc": np.asarray(f["fc_group"], dtype=np.float32)}

    # Fitted parameters for both models
    fit_dir = PROJ_DIR / "results" / "model_rest" / args.species / f"id-{args.id}" / "fit"
    p_het = load_best_params(fit_dir / args.hmap_label / "best_model.h5")
    p_hom = load_best_params(fit_dir / "None" / "best_model.h5")
    if p_het["alpha"] is None:
        raise KeyError(f"No alpha found for heterogeneous model {args.hmap_label}")
    print("Homogeneous", p_hom, "\nHeterogeneous", p_het)

    # Solvers
    hetero_map = load_hmap(args.hmap_label, species=args.species, density=args.density)
    models = {
        "homogeneous": dict(solver=build_solver(surf, medmask, args.n_modes), **p_hom),
        "heterogeneous": dict(
            solver=build_solver(surf, medmask, args.n_modes, hetero_map, p_het["alpha"]), **p_het
        ),
    }

    def simulate_activity(model, seed):
        return model["solver"].sim_nft_waves(
            dt=cfg["dt_model"], nt=nt_model, seed=seed, cache_input=True,
            r=model["r"], gamma=model["gamma"],
        )

    def to_bold(model, activity, **balloon_kw):
        bold = model["solver"].balloon_model(activity, cfg["dt_model"], **balloon_kw)
        bold = bold[:, TSTEADY:][:, ::ds]
        return zscore(bold, axis=1).astype(np.float32)

    def score(bold):
        outputs = analyze_bold(
            bold, dt_emp=cfg["dt_emp"], band_freq=BAND_FREQ, metrics=METRICS, cpc_seed=365
        )
        return evaluate_model(outputs, emp, metrics=METRICS)

    configs = build_configs(args.params, args.multipliers)
    shape = (n_verts, cfg["nt_emp"], args.n_runs)
    bold_all = {(m, c[0]): np.empty(shape, np.float32) for m in models for c in configs}
    # bold_floor = {m: np.empty(shape, np.float32) for m in models}

    # Simulate activity and BOLD for each model and HRF setting
    for i in range(args.n_runs):
        print(f"Run {i + 1}/{args.n_runs}")
        for mname, model in models.items():
            act = simulate_activity(model, args.noise_seed + i)
            for label, _, _, kw in configs:
                bold_all[(mname, label)][:, :, i] = to_bold(model, act, **kw)
            # Independent seed set at default HRF for the noise floor
            # act_b = simulate_activity(model, args.noise_seed + 1000 + i)
            # bold_floor[mname][:, :, i] = to_bold(model, act_b)

    # Compute scores and save to CSV
    rows = []
    for mname in models:
        for label, param, m, kw in configs:
            s = score(bold_all[(mname, label)])
            rows.append(dict(model=mname, config=label, param=param, multiplier=m,
                             value=kw[param] if param in kw else BALLOON_DEFAULTS[param],
                             **{k: float(s[k]) for k in METRICS}))
        # s = score(bold_floor[mname])
        # rows.append(dict(model=mname, config="noise_floor", param="noise_floor", multiplier=1.0,
        #                  value=np.nan,
        #                  **{k: float(s[k]) for k in METRICS}))

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "hrf_sensitivity.csv", index=False)

    # Fit gain = heterogeneous minus homogeneous, per HRF setting
    keys = ["config", "param", "multiplier", "value"]
    hom = df[df["model"] == "homogeneous"].set_index(keys)[METRICS]
    het = df[df["model"] == "heterogeneous"].set_index(keys)[METRICS]
    gain_df = (het - hom).reset_index()
    gain_df.to_csv(out_dir / "hrf_fit_gain.csv", index=False)
    print(df.to_string(index=False))
    print(gain_df.to_string(index=False))

    # Two panel figure: (a) absolute FC fit versus HRF multiplier for homo and hetero
    # (b): fc fit gain versus multiplier
    for param in args.params:
        fig, axs = plt.subplots(2, 2, figsize=(8, 6))
        for i, metric in enumerate(METRICS):
            # plot absolute FC fit
            sns.barplot(
                data=df[df["param"] == param], x="multiplier", y=metric, hue="model", ax=axs[i, 0]
            )
            axs[i, 0].set_xlabel(f"{param} multiplier")
            axs[i, 0].set_ylabel("FC Fit")
            axs[i, 0].legend()
            axs[i, 0].set_ylim([0, 1])
            axs[i, 0].set_title(METRIC_LABELS[metric], x=1.2, fontsize=24)

            # Plot FC fit gain
            gain_param = gain_df[gain_df["param"] == param]
            axs[i, 1].plot(
                gain_param["multiplier"], gain_param[metric], 
                ".", label="Gain")
            axs[i, 1].set_xlabel(f"{param} multiplier")
            axs[i, 1].set_ylabel("FC Fit Gain")
            axs[i, 1].legend()
        
        plt.tight_layout()
        fig.savefig(out_dir / f"hrf_sensitivity_{param}.png", dpi=300)

if __name__ == "__main__":
    main()
    