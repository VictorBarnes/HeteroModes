"""Fit heterogeneous and/or anisotropic wave simulations to empirical data."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import fbpca
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import optuna
from plotly.subplots import make_subplots
from scipy.stats import ks_2samp
from scipy.stats import zscore

from heteromodes.restingstate import (
    calc_edge_fc,
    calc_fc,
    calc_fcd,
    calc_hilbert,
    calc_node_fc,
)
from heteromodes.utils import get_project_root, load_hmap
from neuromodes.eigen import EigenSolver
from neuromodes.io import fetch_example_surf
from neuromodes.mesh import unmask_data
from neuromodes.stats import (
    _mass_to_areas,
    sigmoid_rescale,
    zscorew,
)
from nsbutils.plotting_pyvista import plot_surf


PROJ_DIR = get_project_root()
DT_EMP = 0.72
NT_EMP = 1200
EMP_RUNS = (("1", "LR"), ("1", "RL"), ("2", "LR"), ("2", "RL"))
TSTEADY = 550
SEED = 365
N_CPCS = 3
BLOCK_SIZE = 10 + N_CPCS
METRIC_CHOICES = ("r_edge", "r_node", "ks_fcd", "s_phase")
PARAM_ORDER = ("r", "gamma", "alpha", "beta")
DEFAULTS = {"r": 18.0, "gamma": 116.0, "alpha": 0.0, "beta": 0.0}
_CPCA_RNG_LOCK = threading.Lock()


@dataclass(frozen=True)
class GridSpec:
    min: float
    max: float
    step: float


def parse_grid3(values: Sequence[float], name: str) -> GridSpec:
    min_val, max_val, step = (float(value) for value in values)
    if max_val < min_val:
        min_val, max_val = max_val, min_val
    if step <= 0:
        raise ValueError(f"{name} step must be > 0")
    n_steps = (max_val - min_val) / step
    if not np.isclose(n_steps, round(n_steps), rtol=0.0, atol=1e-10):
        raise ValueError(
            f"{name}: (max - min) must be an integer multiple of step. "
            f"Received min={min_val}, max={max_val}, step={step}."
        )
    return GridSpec(min=min_val, max=max_val, step=step)


def _build_param_specs(
    args: argparse.Namespace,
) -> tuple[dict[str, GridSpec], dict[str, float], dict[str, float]]:
    free_params: dict[str, GridSpec] = {}
    for name in PARAM_ORDER:
        values = getattr(args, name)
        if values is not None:
            free_params[name] = parse_grid3(values, name)

    fixed_params = {
        name: DEFAULTS[name] for name in PARAM_ORDER if name not in free_params
    }
    return free_params, fixed_params, DEFAULTS.copy()


def _collect_config_mismatches(
    expected: Any,
    actual: Any,
    prefix: str = "",
) -> list[str]:
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        mismatches: list[str] = []
        for key in sorted(set(expected) | set(actual)):
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            if key not in expected:
                mismatches.append(f"{child_prefix}: unexpected current value")
            elif key not in actual:
                mismatches.append(f"{child_prefix}: missing current value")
            else:
                mismatches.extend(
                    _collect_config_mismatches(
                        expected[key], actual[key], child_prefix
                    )
                )
        return mismatches
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [
                f"{prefix}: expected list length {len(expected)}, "
                f"got {len(actual)}"
            ]
        mismatches = []
        for index, (expected_item, actual_item) in enumerate(
            zip(expected, actual)
        ):
            mismatches.extend(
                _collect_config_mismatches(
                    expected_item, actual_item, f"{prefix}[{index}]"
                )
            )
        return mismatches
    return [] if expected == actual else [
        f"{prefix}: expected {expected!r}, got {actual!r}"
    ]


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    tmp_path.replace(path)


def _next_run_id(results_dir: Path) -> int:
    run_ids = []
    if results_dir.exists():
        for child in results_dir.iterdir():
            if child.is_dir() and child.name.startswith("id-"):
                suffix = child.name.removeprefix("id-")
                if suffix.isdigit() and int(suffix) > 0:
                    run_ids.append(int(suffix))
    return max(run_ids, default=0) + 1


def _create_run_dir(results_dir: Path, requested_id: Optional[int]) -> tuple[int, Path]:
    results_dir.mkdir(parents=True, exist_ok=True)
    if requested_id == 0:
        # Requested to overwrite the previous run; delete it if it exists
        run_dir = results_dir / "id-0"
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=False)
        return 0, run_dir
    if requested_id is not None:
        run_id = int(requested_id)
        run_dir = results_dir / f"id-{run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_id, run_dir

    run_id = _next_run_id(results_dir)
    while True:
        run_dir = results_dir / f"id-{run_id}"
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            return run_id, run_dir
        except FileExistsError:
            run_id = _next_run_id(results_dir)


def _get_journal_storage(journal_path: Path) -> optuna.storages.JournalStorage:
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from optuna.storages.journal import JournalFileBackend
    except ImportError:
        from optuna.storages import JournalFileStorage as JournalFileBackend
    return optuna.storages.JournalStorage(JournalFileBackend(str(journal_path)))


class ConvergenceCallback:
    """Stop when the best objective has not improved for the patience window."""

    def __init__(
        self,
        patience_trials: int = 50,
        tol: float = 1e-4,
        min_trials: int = 150,
    ) -> None:
        if patience_trials < 1:
            raise ValueError("patience_trials must be >= 1")
        if tol < 0:
            raise ValueError("tol must be >= 0")
        if min_trials < 0:
            raise ValueError("min_trials must be >= 0")
        self.patience_trials = int(patience_trials)
        self.tol = float(tol)
        self.min_trials = int(min_trials)
        self.best_value: Optional[float] = None
        self.last_improvement_completed: Optional[int] = None

    def __call__(
        self,
        study: optuna.study.Study,
        trial: optuna.trial.FrozenTrial,
    ) -> None:
        if (
            trial.state != optuna.trial.TrialState.COMPLETE
            or trial.value is None
            or not np.isfinite(trial.value)
        ):
            return
        completed_trials = [
            item
            for item in study.trials
            if item.state == optuna.trial.TrialState.COMPLETE
            and item.value is not None
            and np.isfinite(item.value)
        ]
        n_completed = len(completed_trials)
        current_best = float(study.best_value)
        if self.best_value is None:
            self.best_value = current_best
            self.last_improvement_completed = n_completed
            return
        if current_best < self.best_value - self.tol:
            self.best_value = current_best
            self.last_improvement_completed = n_completed
            return
        if (
            n_completed >= self.min_trials
            and self.last_improvement_completed is not None
            and n_completed - self.last_improvement_completed
            >= self.patience_trials
        ):
            print(
                "Stopping after no best-objective improvement of at least "
                f"{self.tol:g} for {self.patience_trials} completed trials."
            )
            study.stop()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optimize resting-state wave-model parameters with Optuna."
    )
    parser.add_argument("--id", type=int, default=None)
    parser.add_argument("--surf_level", type=str, required=True)
    parser.add_argument("--map_level", type=str, required=True)
    parser.add_argument("--fmri_level", type=str, required=True)
    parser.add_argument("--den", type=str, choices=("4k", "32k"), default="32k")
    parser.add_argument("--hetero", type=str, default="homogeneous")
    parser.add_argument("--aniso", type=str, default="isotropic")
    parser.add_argument("--band_freq", type=float, nargs=2, default=(0.01, 0.1))
    parser.add_argument("--n_modes", type=int, default=400)
    parser.add_argument("--dt_model", type=float, default=0.005)
    parser.add_argument(
        "--dtype", choices=("float32", "float64"), default="float64"
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=METRIC_CHOICES,
        default=["r_edge", "r_node", "s_phase"],
    )
    for name in PARAM_ORDER:
        parser.add_argument(
            f"--{name}",
            type=float,
            nargs=3,
            default=None,
            metavar=("MIN", "MAX", "STEP"),
        )
    parser.add_argument("--n_jobs", type=int, default=1)
    parser.add_argument("--min_trials", type=int, default=150)
    parser.add_argument("--max_trials", type=int, default=500)
    parser.add_argument("--opt_seed", type=int, default=365)
    parser.add_argument("--conv_patience", type=int, default=50)
    parser.add_argument("--conv_tol", type=float, default=1e-4)
    args = parser.parse_args()
    args.metrics = list(dict.fromkeys(args.metrics))
    return args


def _validate_args(args: argparse.Namespace) -> None:
    if args.id is not None and args.id < 0:
        raise ValueError("--id must be >= 0")
    for level_name in ("surf_level", "map_level", "fmri_level"):
        level = getattr(args, level_name)
        if not level or not level.strip():
            raise ValueError(f"--{level_name} must be a subject ID or 'group'")
    if args.fmri_level == "group":
        raise ValueError(
            "--fmri_level group is not supported until memory-safe pooled "
            "CPCA is implemented; provide an individual subject ID."
        )
    if args.n_modes < 1 or args.n_jobs < 1:
        raise ValueError("n_modes and n_jobs must both be >= 1")
    if args.max_trials < 1 or args.min_trials < 0:
        raise ValueError("max_trials must be >= 1 and min_trials must be >= 0")
    if not args.metrics:
        raise ValueError("At least one metric must be supplied via --metrics")
    if args.dt_model <= 0 or args.dt_model > DT_EMP:
        raise ValueError("dt_model must be > 0 and no greater than the empirical TR")
    downsample_factor = DT_EMP / args.dt_model
    if not np.isclose(downsample_factor, round(downsample_factor), atol=1e-10):
        raise ValueError(
            "dt_emp / dt_model must be an integer for the requested downsampling"
        )
    if args.band_freq[0] <= 0 or args.band_freq[1] >= 1 / (2 * DT_EMP):
        raise ValueError("band_freq must be positive and below the empirical Nyquist")
    if args.band_freq[0] >= args.band_freq[1]:
        raise ValueError("band_freq lower limit must be below its upper limit")
    if args.hetero == "homogeneous" and args.alpha is not None:
        raise ValueError("Optimizing alpha requires a non-homogeneous --hetero map")
    if args.aniso == "isotropic" and args.beta is not None:
        raise ValueError("Optimizing beta requires a non-isotropic --aniso map")
    if args.map_level != "group":
        unsupported_maps = {
            value
            for value, neutral in (
                (args.hetero, "homogeneous"),
                (args.aniso, "isotropic"),
            )
            if value != neutral and value != "myelinmap"
        }
        if unsupported_maps:
            raise ValueError(
                "Subject-level maps currently support only 'myelinmap'; "
                f"unsupported map label(s): {', '.join(sorted(unsupported_maps))}"
            )


def _load_empirical_bold(
    subj_id: str,
    den: str,
    medmask: np.ndarray,
    dtype: str,
) -> np.ndarray:
    dtype = np.float32 if dtype == "float32" else np.float64
    expected_nverts = int(np.count_nonzero(medmask))
    # Store BOLD in shape (vertices, runs, timepoints) so we can use .reshape() to concatenate
    # runs end to end. Storing BOLD in shape (vertices, timepoints, runs) would incorrectly
    # interleave runs when reshaping to (vertices, timepoints * runs).
    bold_storage = np.empty(
        (expected_nverts, len(EMP_RUNS), NT_EMP), dtype=dtype
    )
    for run_idx, (session, acquisition) in enumerate(EMP_RUNS):
        path = (
            Path(PROJ_DIR)
            / "data"
            / "empirical"
            / "human"
            / "test-retest"
            / subj_id
            / "retest"
            / (
                f"rfMRI_REST{session}_{acquisition}_Atlas_MSMAll_hp2000_"
                f"clean_rclean_tclean_{den}.L.func.gii"
            )
        )
        if not path.exists():
            raise FileNotFoundError(f"Empirical fMRI file not found: {path}")
        raw_bold = np.asarray(nib.load(str(path)).agg_data(), dtype=dtype)
        expected_shape = (NT_EMP, medmask.size)
        if raw_bold.shape != expected_shape:
            raise ValueError(
                f"Empirical fMRI data shape mismatch in {path}: "
                f"{raw_bold.shape}; expected {expected_shape}"
            )
        run_bold = zscore(raw_bold[:, medmask].T, axis=1).astype(
            dtype, copy=False
        )
        if not np.isfinite(run_bold).all():
            raise ValueError(f"Non-finite empirical BOLD values found in {path}")
        bold_storage[:, run_idx, :] = run_bold
    return bold_storage


def _load_subject_map(
    subj_id: str,
    den: str,
    medmask: np.ndarray,
) -> np.ndarray:
    path = (
        Path(PROJ_DIR)
        / "data"
        / "empirical"
        / "human"
        / "test-retest"
        / subj_id
        / "retest"
        / f"{subj_id}.L.MyelinMap_BC_MSMAll.{den}_fs_LR.func.gii"
    )
    if not path.exists():
        raise FileNotFoundError(
            f"Subject heterogeneity/aniso map not found: {path}"
        )
    data = np.asarray(nib.load(str(path)).agg_data()).squeeze()
    if data.shape != medmask.shape:
        raise ValueError(
            f"Subject map shape mismatch in {path}: {data.shape}; "
            f"expected {medmask.shape}"
        )
    return data[medmask]


def _prepare_solver_maps(
    solver: EigenSolver,
    hetero_map: Optional[np.ndarray],
    aniso_map: Optional[np.ndarray],
    params: Mapping[str, float],
) -> tuple[
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[tuple[np.ndarray, np.ndarray]],
]:
    hetero_scaled = None
    if hetero_map is not None:
        hetero_scaled = sigmoid_rescale(
            zscorew(hetero_map, mass=solver.mass),
            steepness=float(params["alpha"]),
            lower=0.0,
            upper=2.0,
        )
    aniso_factors = None
    aniso_basis = None
    if aniso_map is not None:
        aniso_u1, aniso_u2, aniso_factors = solver.compute_gradient_aniso(
            aniso_map,
            beta=float(params["beta"]),
        )
        aniso_basis = (aniso_u1, aniso_u2)
    return hetero_scaled, aniso_factors, aniso_basis


def _simulate_bold(
    *,
    surf: Any,
    medmask: np.ndarray,
    hetero_map: Optional[np.ndarray],
    aniso_map: Optional[np.ndarray],
    params: Mapping[str, float],
    args: argparse.Namespace,
    n_runs: int,
) -> tuple[np.ndarray, EigenSolver]:
    dtype = np.float32 if args.dtype == "float32" else np.float64
    solver = EigenSolver(geometry=surf, mask=medmask, dtype=dtype)
    hetero_map, aniso_factors, aniso_basis = _prepare_solver_maps(
        solver, hetero_map, aniso_map, params
    )
    solver.solve(
        n_modes=int(args.n_modes),
        hetero=hetero_map,
        aniso=aniso_factors,
        aniso_basis=aniso_basis,
        seed=SEED,
    )

    downsample_factor = int(round(DT_EMP / args.dt_model))
    nt_model = int(NT_EMP * downsample_factor) + TSTEADY
    # Store BOLD in shape (vertices, runs, timepoints) so we can use .reshape() to concatenate
    # runs end to end. Storing BOLD in shape (vertices, timepoints, runs) would incorrectly
    # interleave runs when reshaping to (vertices, timepoints * runs).
    bold_storage = np.empty((solver.n_verts, n_runs, NT_EMP), dtype=dtype)
    for run_idx in range(n_runs):
        neural_modal = solver.sim_nft_waves(
            nt=nt_model,
            dt=args.dt_model,
            r=float(params["r"]),
            gamma=float(params["gamma"]),
            seed=SEED + run_idx,
            cache_input=True,
            output_space="modal",
        ).astype(dtype, copy=False)
        bold_modal = solver.balloon_model(
            neural_modal,
            dt=args.dt_model,
            output_space="modal",
        ).astype(dtype, copy=False)
        bold_run = solver.emodes @ bold_modal[:, TSTEADY:][:, ::downsample_factor]
        bold_run = zscore(bold_run, axis=1).astype(dtype, copy=False)
        if bold_run.shape != (solver.n_verts, NT_EMP):
            raise ValueError(
                f"Simulated BOLD shape mismatch: {bold_run.shape}; expected "
                f"({solver.n_verts}, {NT_EMP})"
            )
        bold_storage[:, run_idx, :] = bold_run
    return bold_storage, solver


def _run_cpca(
    bold_runs: np.ndarray,
    band_freq: Sequence[float],
) -> dict[str, np.ndarray]:
    if bold_runs.ndim != 3:
        raise ValueError(
            "CPCA input must have shape (vertices, runs, timepoints); "
            f"received {bold_runs.shape}"
        )
    n_runs = bold_runs.shape[1]
    if n_runs == 0:
        raise ValueError("CPCA input must contain at least one run")
    analytic: Optional[np.ndarray] = None
    expected_run_shape: Optional[tuple[int, int]] = None
    for run_idx in range(n_runs):
        run_bold = bold_runs[:, run_idx, :]
        run_gsr = run_bold - np.mean(run_bold, axis=0, keepdims=True)
        run_analytic = calc_hilbert(
            run_gsr,
            fnq=1.0 / (2 * DT_EMP),
            band_freq=(float(band_freq[0]), float(band_freq[1])),
        ).T
        if analytic is None:
            expected_run_shape = run_analytic.shape
            analytic = np.empty(
                (
                    run_analytic.shape[0] * n_runs,
                    run_analytic.shape[1],
                ),
                dtype=run_analytic.dtype,
            )
        elif run_analytic.shape != expected_run_shape:
            raise ValueError(
                "Hilbert output shape differs between runs: "
                f"expected {expected_run_shape}, got {run_analytic.shape}"
            )
        start = run_idx * run_analytic.shape[0]
        analytic[start : start + run_analytic.shape[0]] = run_analytic
    if analytic is None:
        raise RuntimeError("No analytic CPCA data were generated")
    with _CPCA_RNG_LOCK:
        rng_state = np.random.get_state()
        np.random.seed(SEED)
        try:
            _, singular_values, components = fbpca.pca(
                analytic,
                k=N_CPCS,
                n_iter=20,
                l=BLOCK_SIZE,
            )
        finally:
            np.random.set_state(rng_state)
    return {
        "analytic": analytic,
        "singular_values": singular_values,
        "components": components,
    }

# TODO: move to heteromodes.restingstate
def phase_similarity(
    empirical: np.ndarray,
    simulated: np.ndarray,
    mass: np.ndarray,
    allow_conj: bool = True,
) -> tuple[float, bool]:
    """Amplitude- and area-weighted mean resultant length of phase offsets."""
    empirical = np.asarray(empirical)
    simulated = np.asarray(simulated)
    areas = _mass_to_areas(mass, empirical.shape[0])
    weights = areas * np.abs(empirical)
    valid = (
        np.isfinite(empirical)
        & np.isfinite(simulated)
        & np.isfinite(weights)
    )
    weights = np.where(valid, weights, 0.0)
    weight_sum = float(np.sum(weights))
    if weight_sum <= 0:
        raise ValueError("Cannot calculate phase similarity with zero total weight")

    def resultant(candidate: np.ndarray) -> float:
        offsets = np.zeros_like(weights)
        offsets[valid] = (
            np.angle(candidate[valid]) - np.angle(empirical[valid])
        )
        return float(np.abs(np.sum(weights * np.exp(1j * offsets)) / weight_sum))

    score = resultant(simulated)
    if allow_conj:
        conjugate_score = resultant(np.conj(simulated))
        if conjugate_score > score:
            return conjugate_score, True
    return score, False


def _compute_outputs(
    bold_runs: np.ndarray,
    metrics: Sequence[str],
    band_freq: Sequence[float],
    *,
    cpca: bool,
) -> dict[str, Any]:
    if bold_runs.ndim != 3:
        raise ValueError(
            "BOLD input must have shape (vertices, runs, timepoints); "
            f"received {bold_runs.shape}"
        )
    outputs: dict[str, Any] = {}
    if "r_edge" in metrics or "r_node" in metrics:
        bold_concat = bold_runs.reshape(bold_runs.shape[0], -1)
        outputs["fc"] = calc_fc(bold_concat)
    if "ks_fcd" in metrics:
        outputs["fcd"] = np.concatenate(
            [
                calc_fcd(
                    bold_runs[:, run_idx, :],
                    fnq=1.0 / (2 * DT_EMP),
                    band_freq=(float(band_freq[0]), float(band_freq[1])),
                )
                for run_idx in range(bold_runs.shape[1])
            ]
        )
    if cpca:
        outputs["cpca"] = _run_cpca(bold_runs, band_freq)
    return outputs


def _evaluate_outputs(
    model: Mapping[str, Any],
    empirical: Mapping[str, Any],
    metrics: Sequence[str],
    mass: np.ndarray,
) -> dict[str, float]:
    scores: dict[str, float] = {}
    if "r_edge" in metrics:
        model_edges = calc_edge_fc(model["fc"], fisher_z=True)
        empirical_edges = calc_edge_fc(empirical["fc"], fisher_z=True)
        scores["r_edge"] = float(np.corrcoef(model_edges, empirical_edges)[0, 1])
    if "r_node" in metrics:
        model_nodes = calc_node_fc(model["fc"])
        empirical_nodes = calc_node_fc(empirical["fc"])
        scores["r_node"] = float(np.corrcoef(model_nodes, empirical_nodes)[0, 1])
    if "ks_fcd" in metrics:
        scores["ks_fcd"] = float(
            1.0 - ks_2samp(model["fcd"], empirical["fcd"]).statistic
        )
    if "s_phase" in metrics:
        scores["s_phase"] = phase_similarity(
            empirical["cpca"]["components"][0],
            model["cpca"]["components"][0],
            mass,
            allow_conj=True,
        )[0]
    if not np.isfinite(list(scores.values())).all():
        raise ValueError(f"Non-finite metric value(s): {scores}")
    return scores


def _load_plot_surf_dict(surf: Any) -> dict[str, dict[str, np.ndarray]]:
    if isinstance(surf, (str, Path)):
        surf_gii = nib.load(str(surf))
        vertices = np.asarray(surf_gii.darrays[0].data, dtype=float)
        faces = np.asarray(surf_gii.darrays[1].data, dtype=int)
    else:
        vertices = np.asarray(surf.v, dtype=float)
        faces = np.asarray(surf.t, dtype=int)
    return {"lh": {"v": vertices, "t": faces}}


def _plot_fc(
    save_path: Path,
    empirical_fc: np.ndarray,
    model_fc: Optional[np.ndarray] = None,
) -> None:
    if model_fc is None:
        fig, ax = plt.subplots(figsize=(7, 6))
        image = ax.imshow(empirical_fc, cmap="seismic", vmin=-1, vmax=1)
        ax.set_title("Empirical FC")
        ax.set_xlabel("Vertex")
        ax.set_ylabel("Vertex")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
        for ax, matrix, title in zip(
            axes, (empirical_fc, model_fc), ("Empirical FC", "Model FC")
        ):
            image = ax.imshow(matrix, cmap="seismic", vmin=-1, vmax=1)
            ax.set_title(title)
            ax.set_xlabel("Vertex")
            ax.set_ylabel("Vertex")
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_node_fc(
    save_path: Path,
    surf_dict: Mapping[str, Any],
    medmask: np.ndarray,
    empirical_fc: np.ndarray,
    model_fc: Optional[np.ndarray] = None,
) -> None:
    empirical_node = calc_node_fc(empirical_fc)
    if model_fc is None:
        fig, axes = plt.subplots(1, 1, figsize=(8, 5), squeeze=False)
        plot_data = [(axes[0, 0], empirical_node, "Empirical node FC")]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), squeeze=False)
        plot_data = [
            (axes[0, 0], empirical_node, "Empirical node FC"),
            (axes[0, 1], calc_node_fc(model_fc), "Model node FC"),
        ]
    for ax, node_values, title in plot_data:
        plot_surf(
            surf=surf_dict,
            data={"lh": unmask_data(node_values, medmask)},
            views=["lateral", "medial"],
            layout_indiv="row",
            layout_group="row",
            cmap="turbo",
            cbar=True,
            ax=ax,
        )
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_fcd(
    save_path: Path,
    empirical_fcd: np.ndarray,
    model_fcd: Optional[np.ndarray] = None,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(
        np.asarray(empirical_fcd).ravel(),
        bins=50,
        density=True,
        alpha=0.55,
        label="Empirical",
    )
    if model_fcd is not None:
        ax.hist(
            np.asarray(model_fcd).ravel(),
            bins=50,
            density=True,
            alpha=0.55,
            label="Model",
        )
    ax.set_xlabel("Functional coupling similarity")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_cpca(
    save_path: Path,
    empirical_cpca: Mapping[str, np.ndarray],
    best_cpca: Optional[Mapping[str, np.ndarray]],
    surf_dict: Mapping[str, Any],
    medmask: np.ndarray,
) -> None:
    rows = [("Empirical", empirical_cpca)]
    if best_cpca is not None:
        rows.append(("Best trial", best_cpca))

    fig, axes = plt.subplots(
        len(rows),
        3,
        figsize=(14, 5 * len(rows)),
        width_ratios=(1, 0.3, 2),
        squeeze=False,
    )
    for row_idx, (row_title, cpca_results) in enumerate(rows):
        row_axes = axes[row_idx]
        components = cpca_results["components"]
        singular_values = cpca_results["singular_values"]
        analytic = cpca_results["analytic"]
        explained_variance = singular_values**2 / np.sum(np.abs(analytic) ** 2)
        first_component = components[0]

        row_axes[0].plot(
            first_component.real,
            first_component.imag,
            ".",
            markersize=1,
        )
        row_axes[0].axvline(0, color="k", linestyle="--", linewidth=1)
        row_axes[0].axhline(0, color="k", linestyle="--", linewidth=1)
        row_axes[0].set_xlabel("Real part")
        row_axes[0].set_ylabel("Imaginary part")
        row_axes[0].set_aspect("equal", adjustable="box")
        row_axes[0].set_title(f"{row_title}: First complex PC")

        row_axes[1].bar(np.arange(1, N_CPCS + 1), explained_variance[:N_CPCS])
        row_axes[1].set_xticks(np.arange(1, N_CPCS + 1))
        row_axes[1].set_xlabel("Principal component")
        row_axes[1].set_ylabel("Explained variance ratio")
        row_axes[1].set_title(f"{row_title}: First three components")

        phase = np.angle(first_component)
        clim = max(float(np.max(np.abs(phase))), np.finfo(float).eps)
        plot_surf(
            surf=surf_dict,
            data={"lh": unmask_data(phase, medmask)},
            views=["lateral", "medial"],
            layout_indiv="row",
            layout_group="row",
            cmap="hsv",
            clim=(-clim, clim),
            cbar=True,
            ax=row_axes[2],
        )
        row_axes[2].set_title(f"{row_title}: First-PC phase (radians)")

    title = "CPCA results: empirical and best trial" if best_cpca else "Empirical CPCA"
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_requested_outputs(
    *,
    prefix: str,
    output_dir: Path,
    outputs: Mapping[str, Any],
    metrics: Sequence[str],
    surf_dict: Mapping[str, Any],
    medmask: np.ndarray,
    empirical_outputs: Optional[Mapping[str, Any]] = None,
) -> None:
    comparison = empirical_outputs is not None
    if "r_edge" in metrics:
        _plot_fc(
            output_dir / f"{prefix}_r_edge_fc.png",
            empirical_outputs["fc"] if comparison else outputs["fc"],
            outputs["fc"] if comparison else None,
        )
    if "r_node" in metrics:
        _plot_node_fc(
            output_dir / f"{prefix}_r_node_brain.png",
            surf_dict,
            medmask,
            empirical_outputs["fc"] if comparison else outputs["fc"],
            outputs["fc"] if comparison else None,
        )
    if "ks_fcd" in metrics:
        _plot_fcd(
            output_dir / f"{prefix}_ks_fcd_density.png",
            empirical_outputs["fcd"] if comparison else outputs["fcd"],
            outputs["fcd"] if comparison else None,
        )
    if "s_phase" in metrics:
        if comparison:
            _plot_cpca(
                output_dir / f"{prefix}_s_phase_cpca.png",
                empirical_outputs["cpca"],
                outputs["cpca"],
                surf_dict,
                medmask,
            )
        else:
            _plot_cpca(
                output_dir / f"{prefix}_s_phase_cpca.png",
                outputs["cpca"],
                None,
                surf_dict,
                medmask,
            )


def _save_optuna_visualizations(
    study: optuna.study.Study,
    output_dir: Path,
    free_param_names: Sequence[str],
    metrics: Sequence[str],
) -> None:
    # Generate summary plot (optimization history and parameter importance)
    history = optuna.visualization.plot_optimization_history(study)
    importances = optuna.visualization.plot_param_importances(study)
    summary_figure = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Optimization history", "Parameter importance"),
    )
    for trace in history.data:
        summary_figure.add_trace(trace, row=1, col=1)
    for trace in importances.data:
        summary_figure.add_trace(trace, row=1, col=2)
    summary_figure.update_layout(
        title_text="Optuna optimization summary",
        showlegend=False,
    )
    summary_figure.write_html(str(output_dir / "optuna_summary_plots.html"))

    if len(free_param_names) < 2:
        return

    # Plot parameter contour plots for the objective and each metric
    objective_contour = optuna.visualization.plot_contour(
        study,
        params=list(free_param_names),
    )
    objective_contour.update_layout(
        width=1000,
        height=1000,
    )
    objective_contour.write_html(
        str(output_dir / "parameter_contour.html")
    )
    for metric in metrics:
        metric_contour = optuna.visualization.plot_contour(
            study,
            params=list(free_param_names),
            target=lambda trial, metric_name=metric: float(
                trial.user_attrs[metric_name]
            ),
            target_name=metric,
        )
        # Flip the color bar on every contour trace
        metric_contour.for_each_trace(
            lambda t: t.update(reversescale=not t.reversescale), selector=dict(type="contour")
        )
        metric_contour.update_layout(
            width=1000,
            height=1000,
        )
        metric_contour.write_html(
            str(output_dir / f"parameter_contour_{metric}.html")
        )


def main() -> None:
    start_time = time.time()
    args = _parse_args()
    _validate_args(args)
    free_params, fixed_params, defaults = _build_param_specs(args)
    if not free_params:
        raise ValueError(
            "Provide at least one parameter range, e.g. --r MIN MAX STEP"
        )

    results_dir = Path(PROJ_DIR) / "results" / "aniso" / "fit_rest"
    existing_run_dir = (
        args.id is not None
        and args.id != 0
        and (results_dir / f"id-{args.id}").exists()
    )
    run_id, run_dir = _create_run_dir(results_dir, args.id)
    study_name = f"fit-rest_cpca_id-{run_id}"

    critical_config = {
        key: list(value) if isinstance(value, tuple) else value
        for key, value in vars(args).items()
        if key != "id"
    }
    critical_config.update(
        {
            "run_id": run_id,
            "study_name": study_name,
            "defaults": defaults,
            "fixed_params": fixed_params,
            "free_parameters": list(free_params),
            "optimization_parameters": {
                name: asdict(spec) for name, spec in free_params.items()
            },
        }
    )
    critical_config_path = run_dir / "critical_config.json"
    if existing_run_dir and not critical_config_path.exists():
        raise ValueError(
            f"Cannot verify arguments for existing run ID {run_id}: "
            f"missing {critical_config_path}"
        )
    if critical_config_path.exists() and run_id != 0:
        stored_config = json.loads(critical_config_path.read_text(encoding="utf-8"))
        mismatches = _collect_config_mismatches(stored_config, critical_config)
        if mismatches:
            raise ValueError(
                f"Run ID {run_id} has configuration mismatches against "
                f"{critical_config_path}:\n - " + "\n - ".join(mismatches)
            )
    else:
        _atomic_write_json(critical_config_path, critical_config)

    cache_dir = results_dir / "_cache_ext_input"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["CACHE_DIR"] = str(cache_dir)

    group_surf, medmask = fetch_example_surf(res=args.den)
    medmask = np.asarray(medmask, dtype=bool)
    if args.surf_level == "group":
        surf = group_surf
    else:
        surf_path = (
            Path(PROJ_DIR)
            / "data"
            / "empirical"
            / "human"
            / "test-retest"
            / args.surf_level
            / "retest"
            / (
                f"{args.surf_level}.L.midthickness_MSMAll."
                f"{args.den}_fs_LR.surf.gii"
            )
        )
        if not surf_path.exists():
            raise FileNotFoundError(f"Subject surface not found: {surf_path}")
        surf = str(surf_path)

    hetero_map = None
    aniso_map = None
    if args.map_level == "group":
        if args.hetero != "homogeneous":
            hetero_map = np.asarray(
                load_hmap(args.hetero, density=args.den)[medmask]
            )
        if args.aniso != "isotropic":
            aniso_map = np.asarray(
                load_hmap(args.aniso, density=args.den)[medmask]
            )
    elif "myelinmap" in (args.hetero, args.aniso):
        subject_map = _load_subject_map(args.map_level, args.den, medmask)
        if args.hetero == "myelinmap":
            hetero_map = subject_map
        if args.aniso == "myelinmap":
            aniso_map = subject_map

    print(
        "Loading empirical fMRI series for subject "
        f"{args.fmri_level} (sessions 1/2, acquisitions LR/RL)"
    )
    emp_bold = _load_empirical_bold(
        args.fmri_level, args.den, medmask, args.dtype
    )
    n_runs = emp_bold.shape[1]

    if "ks_fcd" in args.metrics:
        print(
            "Computing ks_fcd separately for each time series; "
            "this metric can require substantial time and memory."
        )
    emp_outputs = _compute_outputs(
        emp_bold,
        args.metrics,
        args.band_freq,
        cpca="s_phase" in args.metrics,
    )
    surf_dict = _load_plot_surf_dict(surf)

    journal_path = run_dir / "optuna.journal.log"
    storage = _get_journal_storage(journal_path)
    sampler = optuna.samplers.TPESampler(seed=args.opt_seed)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="minimize",
        sampler=sampler,
        load_if_exists=True,
    )
    stored_attrs = study.user_attrs.get("critical_config")
    if stored_attrs is None:
        study.set_user_attr("critical_config", critical_config)
    else:
        mismatches = _collect_config_mismatches(stored_attrs, critical_config)
        if mismatches:
            raise ValueError(
                f"Optuna study {study_name!r} has configuration mismatches:\n - "
                + "\n - ".join(mismatches)
            )

    def objective(trial: optuna.trial.Trial) -> float:
        params = {**defaults, **fixed_params}
        for name, spec in free_params.items():
            params[name] = trial.suggest_float(
                name, spec.min, spec.max, step=spec.step
            )
        try:
            model_bold, solver = _simulate_bold(
                surf=surf,
                medmask=medmask,
                hetero_map=hetero_map,
                aniso_map=aniso_map,
                params=params,
                args=args,
                n_runs=n_runs,
            )
            model_outputs = _compute_outputs(
                model_bold,
                args.metrics,
                args.band_freq,
                cpca="s_phase" in args.metrics,
            )
            scores = _evaluate_outputs(
                model_outputs,
                emp_outputs,
                args.metrics,
                solver.mass,
            )
            score = float(sum(scores[name] for name in args.metrics))
            for name, value in scores.items():
                trial.set_user_attr(name, value)
            trial.set_user_attr("score", score)
            return -score
        except Exception as exc:
            trial.set_user_attr("error", f"{type(exc).__name__}: {exc}")
            raise

    callback = ConvergenceCallback(
        patience_trials=args.conv_patience + args.n_jobs - 1,
        tol=float(args.conv_tol),
        min_trials=args.min_trials,
    )
    n_unique = 1
    for spec in free_params.values():
        n_unique *= int(round((spec.max - spec.min) / spec.step)) + 1
    max_trials = min(args.max_trials, n_unique)
    if n_unique < args.max_trials:
        print(
            f"Search space has {n_unique} unique parameter combinations; "
            f"limiting this run to {max_trials} trials."
        )

    print(f"Starting Optuna study {study_name!r} with {args.n_jobs} workers")
    study.optimize(
        objective,
        n_trials=max_trials,
        n_jobs=args.n_jobs,
        callbacks=[callback],
        catch=(RuntimeError, ValueError, FloatingPointError),
    )
    if not study.best_trials:
        raise RuntimeError("No completed Optuna trials are available.")

    _save_optuna_visualizations(
        study,
        run_dir,
        list(free_params),
        args.metrics,
    )

    best_trial = study.best_trial
    best_params = {**defaults, **fixed_params, **best_trial.params}
    best_bold, best_solver = _simulate_bold(
        surf=surf,
        medmask=medmask,
        hetero_map=hetero_map,
        aniso_map=aniso_map,
        params=best_params,
        args=args,
        n_runs=n_runs,
    )
    best_outputs = _compute_outputs(
        best_bold,
        args.metrics,
        args.band_freq,
        cpca="s_phase" in args.metrics,
    )
    best_scores = _evaluate_outputs(
        best_outputs,
        emp_outputs,
        args.metrics,
        best_solver.mass,
    )
    _plot_requested_outputs(
        prefix="best_trial",
        output_dir=run_dir,
        outputs=best_outputs,
        metrics=args.metrics,
        surf_dict=surf_dict,
        medmask=medmask,
        empirical_outputs=emp_outputs,
    )

    elapsed_hrs = (time.time() - start_time) / 3600
    print(f"Completed trials: {len(study.trials)}")
    print(f"Best trial: {best_trial.number}")
    print(f"Best objective: {best_trial.value:.8f}")
    print(f"Best score: {-best_trial.value:.8f}")
    print(f"Best parameters: {best_params}")
    print(f"Best metrics: {best_scores}")
    print(f"Results directory: {run_dir}")
    print(f"Total optimization time: {elapsed_hrs:.3f} hrs")

    summary = {
        "study_name": study_name,
        "data_levels": {
            "surface": args.surf_level,
            "map": args.map_level,
            "fmri": args.fmri_level,
        },
        "n_runs": n_runs,
        "n_trials": len(study.trials),
        "best_trial_number": best_trial.number,
        "best_objective": float(best_trial.value),
        "best_score": float(-best_trial.value),
        "best_params": best_params,
        "metrics": best_scores,
        "total_time_hrs": round(elapsed_hrs, 3),
    }
    _atomic_write_json(run_dir / "optuna_summary.json", summary)


if __name__ == "__main__":
    main()
