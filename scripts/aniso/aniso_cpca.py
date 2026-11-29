#%%
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import nibabel as nib
from matplotlib import gridspec
import matplotlib.pyplot as plt
from scipy.stats import zscore

import fbpca
from neuromodes.io import fetch_example_surf
from neuromodes.eigen import EigenSolver
from neuromodes.stats import zscorew, sigmoid_rescale, dotw, ssqw, cdistw, _mass_to_areas
from neuromodes.mesh import unmask_data
from nsbutils.plotting_pyvista import plot_surf

from heteromodes.restingstate import calc_hilbert
from heteromodes.utils import get_project_root, load_hmap

from memory_profiler import profile

PROJ_DIR = get_project_root()
DT_EMP = 0.72  # TR in seconds
NT_EMP = 1200
TSTEADY = 550
SEED = 365
N_CPCS = 3
BLOCK_SIZE = 10 + N_CPCS  # number of extra components to compute for stability in CPCA

def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description="Run CPCA on empirical data")
    parser.add_argument("--run_id", type=str, default="test", help="Run ID for saving results")
    parser.add_argument("--subj_id", type=str, default="103818", help="Subject ID for empirical data")
    parser.add_argument("--den", type=str, default="32k", help="Density for surface data")
    parser.add_argument("--band_freq", type=float, nargs=2, default=(0.01, 0.1), help="Frequency band for Hilbert transform")
    parser.add_argument("--n_modes", type=int, default=400, help="Number of modes for wave model")
    parser.add_argument("--dt_model", type=float, default=0.005, help="Time step for wave model")
    parser.add_argument("--r", type=float, default=18, help="Wave model parameter r_s")
    parser.add_argument("--gamma", type=float, default=116, help="Wave model parameter gamma")
    parser.add_argument("--n_runs", type=int, default=4, help="Number of runs for wave model simulation")
    parser.add_argument("--hetero", type=str, default="homogeneous", help="Label for heterogeneity map to use in wave model")
    parser.add_argument("--alpha", type=float, default=0.0, help="Scaling factor for heterogeneity map in wave model")
    parser.add_argument("--aniso", type=str, default="isotropic", help="Label for anisotropy map to use in wave model")
    parser.add_argument("--beta", type=float, default=0.0, help="Scaling factor for anisotropy map in wave model")
    parser.add_argument("--smoothit", type=int, default=10, help="Number of smoothing iterations for anisotropy map in wave model")
    parser.add_argument("--sim_output", type=str, default="bold", help="Type of simulated output to analyze (neural or bold)")
    parser.add_argument("--dtype", type=str, default="float64", help="Data type for computations (float32 or float64)")
    return parser.parse_args()

def _setup_surface_and_masks(subj_id: str, visit: str, den: str) -> Tuple[str, np.ndarray]:
    surf = str(
        PROJ_DIR
        / "data"
        / "empirical"
        / "human"
        / "test-retest"
        / subj_id
        / visit
        / f"{subj_id}.L.midthickness_MSMAll.{den}_fs_LR.surf.gii"
    )
    _, medmask = fetch_example_surf(res=den)

    return surf, medmask

def _load_empirical_fmri(subj_id: str, visit: str, sessions: list, medmask: np.ndarray, den: str) -> np.ndarray:
    bold_data = []
    for session in sessions:
        for acquisition in ("LR", "RL"):
            bold_path = (
                PROJ_DIR
                / "data"
                / "empirical"
                / "human"
                / "test-retest"
                / subj_id
                / visit
                / f"rfMRI_REST{session}_{acquisition}_Atlas_MSMAll_hp2000_clean_rclean_tclean_{den}.L.func.gii"
            )
            bold = np.asarray(nib.load(str(bold_path)).agg_data(), dtype=np.float64)[:, medmask].T
            # Perform GSR
            # bold = bold - np.mean(bold, axis=0, keepdims=True)
            # z-score
            bold_z = zscore(bold, axis=1)#.astype(np.float64, copy=False)
            print(bold_z.dtype)
            if np.isnan(bold_z).any():
                raise ValueError(f"NaN values found in empirical BOLD data: {bold_path}")
            if np.shape(bold_z) != (np.sum(medmask), 1200):
                raise ValueError(
                    f"Empirical BOLD data shape mismatch: {bold_path} has shape {bold_z.shape}, "
                    f"expected ({np.sum(medmask)}, 1200)"
                )
            bold_data.append(bold_z)
    return zscore(np.concatenate(bold_data, axis=1), axis=1).astype(np.float64, copy=False)

def _load_plot_surf_dict(surf_path: str) -> Dict[str, Dict[str, np.ndarray]]:
    surf_gii = nib.load(surf_path)
    vertices = np.asarray(surf_gii.darrays[0].data, dtype=float)
    faces = np.asarray(surf_gii.darrays[1].data, dtype=int)
    return {"lh": {"v": vertices, "t": faces}}
    
def plot_cpca_results(V, s_emp, analytic, mesh, medmask):
    fig = plt.figure(figsize=(10, 8))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1, 1], width_ratios=[1, 1])

    # Plot complex plane
    axs_reim = fig.add_subplot(gs[0, 0])
    axs_reim.plot(V[0, :].real, V[0, :].imag, '.', markersize=1)
    axs_reim.axvline(0, color='k', linestyle='--', linewidth=1)
    axs_reim.axhline(0, color='k', linestyle='--', linewidth=1)
    axs_reim.set_xlabel("Real part")
    axs_reim.set_ylabel("Imaginary part")
    axs_reim.set_aspect('equal', adjustable='box')

    # Plot explained variance
    explained_variance_emp_ratio = s_emp ** 2 / np.sum(np.abs(analytic) ** 2)
    axs_expvar = fig.add_subplot(gs[0, 1])
    axs_expvar.bar(range(1, len(s_emp) + 1), explained_variance_emp_ratio)
    axs_expvar.set_xticks(range(1, len(s_emp) + 1))
    axs_expvar.set_xlabel("Principal component")
    axs_expvar.set_ylabel("Explained variance ratio")

    # Plot amplitude
    axs_amp = fig.add_subplot(gs[1, 0])
    V_amp = np.abs(V[0, :])
    surf_dict = _load_plot_surf_dict(mesh)
    plot_surf(
        surf=surf_dict,
        data={"lh": unmask_data(V_amp, medmask)},
        views=["lateral", "medial"],
        layout_indiv="row",
        layout_group="row",
        cmap="turbo",
        cbar=True,
        ax=axs_amp,
    )
    axs_amp.set_title("Amplitude (a.u.)")

    # Plot phase
    axs_phase = fig.add_subplot(gs[1, 1])
    V_phase = np.angle(V[0, :])
    vmin = -np.max(np.abs(V_phase))
    vmax = np.max(np.abs(V_phase))
    plot_surf(
        surf_dict,
        data={"lh": unmask_data(V_phase, medmask)},
        views=["lateral", "medial"],
        layout_indiv="row",
        layout_group="row",
        cmap="hsv",
        clim=(vmin, vmax),
        cbar=True,
        ax=axs_phase,
    )
    axs_phase.set_title("Phase (radians)")

    plt.tight_layout()

    return fig

def _inner(a, b, mass):
    """Mass-weighted Hermitian inner product, sum(conj(a) * M b)."""
    return dotw(np.conj(a), b, mass)

def _norm(a, mass):
    return np.sqrt(ssqw(a.real, mass) + ssqw(a.imag, mass))

def complex_similarity(a, b, mass, allow_conj=True):
    """a is the empirical component, b the simulated one. Returns (score, flipped)."""
    a, b = np.asarray(a), np.asarray(b)
    denom = _norm(a, mass) * _norm(b, mass)
    s = np.abs(_inner(a, b, mass)) / denom
    if allow_conj:
        s_conj = np.abs(_inner(a, np.conj(b), mass)) / denom
        if s_conj > s:
            return float(s_conj), True
    return float(s), False

def phase_similarity(a, b, mass, allow_conj=True):
    """Amplitude- and area-weighted mean resultant length of the phase offsets."""
    a, b = np.asarray(a), np.asarray(b)
    w = _mass_to_areas(mass, a.shape[0]) * np.abs(a)

    def _R(x):
        return np.abs(np.sum(w * np.exp(1j * (np.angle(x) - np.angle(a)))) / np.sum(w))

    r = _R(b)
    if allow_conj:
        r_conj = _R(np.conj(b))
        if r_conj > r:
            return float(r_conj), True
    return float(r), False

def amplitude_similarity(a, b, mass):
    """Mass-weighted Pearson correlation between amplitude maps."""
    x, y = np.abs(a), np.abs(b)
    return float(1 - cdistw(x, y, mass, metric='correlation')[0, 0])


#%%
# @profile
def main():
    args = parse_args()

    # save configuration to a json file
    id_config = {
        "run_id": args.run_id,
        "subj_id": args.subj_id,
        "band_freq": args.band_freq,
        "n_modes": args.n_modes,
        "dt_model": args.dt_model,
        "r": args.r,
        "gamma": args.gamma,
        "n_runs": args.n_runs,
        "sim_output": args.sim_output,
        "hetero": args.hetero,
        "alpha": args.alpha,
        "aniso": args.aniso,
        "beta": args.beta,
        "smoothit": args.smoothit,
        "dtype": args.dtype
    }
    out_path = Path(PROJ_DIR) / "results" / "aniso" / "cpca" / f"id-{args.run_id}" / args.subj_id
    out_path.mkdir(parents=True, exist_ok=True)
    with open(out_path / "config.json", "w") as f:
        json.dump(id_config, f, indent=4)

    # Set the data type for computations
    if args.dtype == "float32":
        dtype = np.float32
    elif args.dtype == "float64":
        dtype = np.float64
    else:
        raise ValueError(f"Invalid dtype: {args.dtype}. Must be 'float32' or 'float64'.")

    # Load empirical data
    mesh, medmask = _setup_surface_and_masks(args.subj_id, "retest", args.den)                                                   

    # Load empirical BOLD data for a specific subject and visit
    emp_bold = _load_empirical_fmri(args.subj_id, "retest", sessions=[1, 2], medmask=medmask, den=args.den)
    print(emp_bold.shape)
    emp_bold_gsr = emp_bold - np.mean(emp_bold, axis=0, keepdims=True)

    # Run CPCA on empirical data
    emp_analytic = calc_hilbert(emp_bold_gsr, fnq=1.0 / (2 * DT_EMP), band_freq=args.band_freq).T
    _, s_emp, V_emp = fbpca.pca(emp_analytic, k=N_CPCS, n_iter=20, l=BLOCK_SIZE)

    emp_fig = plot_cpca_results(V_emp, s_emp, emp_analytic, mesh, medmask)
    emp_fig.savefig(f"{PROJ_DIR}/results/aniso/cpca/id-{args.run_id}/{args.subj_id}/emp-bold_cpca-results_low-{args.band_freq[0]}_high-{args.band_freq[1]}.png", dpi=300)

    #%% Run wave model and compute CPCA on simulated data

    # set parameters for wave model
    n_modes = args.n_modes
    dt_model = args.dt_model
    r = args.r
    gamma = args.gamma
    n_runs = args.n_runs

    downsample_factor = DT_EMP / dt_model
    nt_model = int(NT_EMP * downsample_factor) + int(TSTEADY)
    print(nt_model)

    solver = EigenSolver(
        mesh, 
        medmask,
        dtype=dtype,
    )
    print(solver)

    # Load heterogeneity and anisotropy maps if provided
    hetero_map = None
    if args.hetero != "homogeneous":
        hetero_map = sigmoid_rescale(
            zscorew(
                load_hmap(args.hetero, density=args.den)[medmask],
                mass=solver.mass
            ),
            steepness=args.alpha,
            lower=0.0, 
            upper=2.0,
        )
    aniso_map = None
    if args.aniso != "isotropic":
        aniso_map = solver.compute_gradient_aniso(
            load_hmap(args.aniso, density=args.den)[medmask],
            beta=args.beta,
            smoothit=args.smoothit
        )

    solver.solve(
        n_modes=n_modes,
        hetero=hetero_map,
        aniso=aniso_map,
        seed=SEED
    )

    sim_output = np.empty((solver.n_verts, NT_EMP * n_runs), dtype=dtype)
    for i in range(n_runs):
        if args.sim_output == "neural":
            # Simulate neural activity using the wave model only
            neural_modal = solver.sim_nft_waves(
                nt=nt_model,
                dt=dt_model,
                r=r,
                gamma=gamma,
                seed=SEED,
                cache_input=True,
                output_space="modal"
            ).astype(dtype, copy=False)
            # Downsample and z-score the simulated neural activity
            sim_output[:, i * NT_EMP:(i + 1) * NT_EMP] = (
                zscore(
                    solver.emodes @ neural_modal[:, TSTEADY:][:, ::int(downsample_factor)],
                    axis=1
                )
            )
        elif args.sim_output == "bold":
            # Simulate BOLD activity using the wave model + Balloon-Windkessel model
            bold_modal = solver.balloon_model(
                solver.sim_nft_waves(
                    nt=nt_model,
                    dt=dt_model,
                    r=r,
                    gamma=gamma,
                    seed=SEED,
                    cache_input=True,
                    output_space="modal"
                ).astype(dtype, copy=False),
                dt=dt_model,
                output_space="modal"
            ).astype(dtype, copy=False)
            sim_output[:, i * NT_EMP:(i + 1) * NT_EMP] = (
                zscore(
                    solver.emodes @ bold_modal[:, TSTEADY:][:, ::int(downsample_factor)],
                    axis=1
                )
            )
        else:
            raise ValueError(f"Invalid sim_output value: {args.sim_output}. Must be 'neural' or 'bold'.")

    # Run CPCA on simulated neural data
    sim_gsr = sim_output - np.mean(sim_output, axis=0, keepdims=True)
    sim_analytic = calc_hilbert(sim_gsr, fnq=1.0 /(2 * DT_EMP), band_freq=args.band_freq).T
    _, s_sim, V_sim = fbpca.pca(sim_analytic, k=N_CPCS, n_iter=20, l=BLOCK_SIZE)

    # Compute similarity between empirical and simulated CPCA results
    emp = np.asarray(V_emp[0, :]).ravel()
    sim = np.asarray(V_sim[0, :]).ravel()

    valid = (
        np.isfinite(emp) & np.isfinite(sim)
        & (np.abs(emp) > 0) & (np.abs(sim) > 0)
    )
    emp, sim = emp[valid], sim[valid]

    # 1. Amplitude-sensitive complex similarity (invariant to global phase)
    sim_complex_similarity = complex_similarity(emp, sim, solver.mass, allow_conj=True)

    # 2. Phase-only comparison, with its own optimal global phase alignment
    sim_phase_similarity = phase_similarity(emp, sim, solver.mass, allow_conj=True)

    # Save similarity results to a JSON file
    similarity_results = {
        "sim_complex_similarity": sim_complex_similarity,
        "sim_phase_similarity": sim_phase_similarity,
    }
    model_label = f"hetero-{args.hetero}_alpha-{args.alpha:.1f}_aniso-{args.aniso}_beta-{args.beta:.1f}"
    with open(f"{out_path}/{model_label}_cpca_similarity.json", "w") as f:
        json.dump(similarity_results, f, indent=4)

    # Plot and save figures
    sim_output_fig = plot_cpca_results(V_sim, s_sim, sim_analytic, mesh, medmask)
    sim_output_fig.savefig(f"{out_path}/{model_label}_{args.sim_output}-cpca-results.png", dpi=300)

if __name__ == "__main__":
    main()