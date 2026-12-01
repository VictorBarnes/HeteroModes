"""Neural field model simulation and resting-state fMRI analysis."""

import fbpca
import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.stats import zscore, ks_2samp
from brainspace.utils.parcellation import reduce_by_labels
from neuromodes.eigen import EigenSolver


def run_model(
    # Solver parameters
    surf, 
    medmask=None, 
    hetero=None,
    alpha=0, 
    aniso=None,
    beta=1.0,
    r=28.9, 
    gamma=116, 
    scaling="sigmoid", 
    lump=False, 
    smoothit=10,
    n_modes=500, 
    # Simulation parameters
    n_runs=5, 
    nt_emp=1200, 
    dt_emp=0.72, 
    dt_model=0.09, 
    tsteady=500, 
    decomp_method="project",
    pde_method="fourier",
    parc=None
):
    """
    Run neural field model simulation and generate BOLD time series.
    
    This function is designed for parallel execution, instantiating the EigenSolver
    internally rather than accepting it as an argument.

    Parameters
    ----------
    surf : Surface object
        Cortical surface for the simulation.
    medmask : array-like, optional
        Binary mask for medial wall regions.
    hetero : array-like, optional
        Heterogeneity map for spatial variation in model parameters.
    alpha : float, default=0
        Scaling parameter for wave propagation speed.
    beta : float, default=1.0
        Spatial smoothing parameter.
    r : float, default=28.9
        Global coupling strength (mm).
    gamma : float, default=116
        Decay parameter for spatial interactions (s^-1)
    scaling : str, default="sigmoid"
        Scaling function type for spatial interactions.
    lump : bool, default=False
        Whether to use mass lumping in finite element method.
    smoothit : int, default=10
        Number of spatial smoothing iterations.
    n_modes : int, default=500
        Number of eigenmodes for spectral decomposition.
    n_runs : int, default=5
        Number of independent simulation runs.
    nt_emp : int, default=1200
        Number of empirical timepoints to return.
    dt_emp : float, default=0.72
        Empirical sampling interval in seconds.
    dt_model : float, default=0.09
        Model simulation time step in seconds.
    tsteady : int, default=500
        Number of initial timepoints to discard as steady-state burn-in.
    decomp_method : str, default="project"
        Eigenmode decomposition method.
    parc : array-like, optional
        Parcellation labels for aggregating vertex-wise activity.

    Returns
    -------
    bold : np.ndarray
        BOLD time series with shape (n_regions, nt_emp, n_runs).
        Returns (None, None) if parameters result in non-physiological wave speeds.
    """
    
    # Initialize eigenmode solver with model parameters
    solver = EigenSolver(
        surf=surf, 
        mask=medmask, 
        hetero=hetero,
        alpha=alpha,
        scaling=scaling, 
        aniso_map=aniso, 
        beta=beta, 
        #TODO: add support for aniso_curv
    )
    solver = solver.solve(
        n_modes=n_modes, 
        fix_mode1=True, 
        standardize=False,
        seed=365,
        lump=lump,
        smoothit=smoothit,
    )

    # Calculate total model timepoints including steady-state period
    downsample_factor = int(dt_emp / dt_model)
    nt_model = int(nt_emp * downsample_factor) + tsteady

    # Determine output dimensions (vertex-wise or parcellated)
    n_regions = solver.n_verts if parc is None else len(np.unique(parc[medmask]))
    bold = np.empty((n_regions, nt_emp, n_runs), dtype=np.float32)
    
    # Run multiple simulations with different random seeds
    for i in range(n_runs):
        # Simulate neural activity and convert to BOLD signal
        bold_i = solver.simulate_waves(
            r=r, 
            gamma=gamma, 
            dt=dt_model, 
            nt=nt_model, 
            seed=i, 
            bold_out=True, 
            decomp_method=decomp_method,
            pde_method=pde_method
        ).astype(np.float32)
        
        # Remove steady-state period
        bold_i = bold_i[:, tsteady:]
        
        # Downsample to empirical sampling rate
        bold_i = bold_i[:, ::downsample_factor]

        # Apply parcellation if provided
        if parc is not None:
            bold_i = reduce_by_labels(bold_i, parc[medmask], axis=1)

        # Z-score normalize each region's time series
        bold[:, :, i] = zscore(bold_i, axis=1).astype(np.float32)

    return bold


def analyze_bold(bold, dt_emp=0.72, band_freq=(0.01, 0.1), 
                 metrics=["edge_fc_corr", "node_fc_corr", "fcd_ks"],
                 cpc_seed=None):
    """
    Compute functional connectivity metrics from BOLD time series.

    Parameters
    ----------
    bold : np.ndarray
        BOLD time series with shape (n_regions, n_timepoints, n_runs).
    dt_emp : float, default=720
        Empirical sampling interval in seconds.
    band_freq : tuple, default=(0.01, 0.1)
        Frequency band (low, high) in Hz for bandpass filtering.
    metrics : list, default=["edge_fc_corr", "node_fc_corr", "fcd_ks"]
        Metrics to compute: "edge_fc_corr", "node_fc_corr", "cpc1", "fcd_ks".
    cpc_seed : int or None, default=None
        Optional NumPy seed used only for CPC extraction (fbpca). Set this to
        a fixed value to make cpc1_corr deterministic across repeated runs.

    Returns
    -------
    outputs : dict
        Dictionary containing requested metrics:
        - 'fc': Functional connectivity matrix
        - 'analytic': Analytic signal from Hilbert transform
        - 'fcd': Functional connectivity dynamics
    """
    outputs = {}
    bold = bold.astype(np.float32, copy=False)
    bold_concat = np.hstack([bold[:, :, i] for i in range(bold.shape[2])], dtype=np.float32)
    
    # Compute functional connectivity if needed
    if "edge_fc_corr" in metrics or "node_fc_corr" in metrics:
        outputs['fc'] = calc_fc(bold_concat)
    
    # Compute phase-based metrics if needed
    if "cpc1_corr" in metrics or 'fcd_ks' in metrics:
        fnq = 0.5 / dt_emp  # Nyquist frequency in Hz

        if "cpc1_corr" in metrics:
            analytic = calc_hilbert(
                bold_concat, fnq=fnq, band_freq=band_freq, k=2
            ).astype(np.complex64)
            ncpcs = 3
            l = 10 + ncpcs
            if cpc_seed is None:
                _, _, V = fbpca.pca(analytic.T, k=ncpcs, n_iter=20, l=l)
            else:
                # Keep this stochastic step reproducible without disturbing global RNG state.
                rng_state = np.random.get_state()
                np.random.seed(int(cpc_seed))
                try:
                    _, _, V = fbpca.pca(analytic.T, k=ncpcs, n_iter=20, l=l)
                finally:
                    np.random.set_state(rng_state)
            outputs['cpcs'] = V.T.astype(np.complex64)
            
        if "fcd_ks" in metrics:
            fcd = [calc_fcd(bold[:, :, i], fnq=fnq, band_freq=band_freq).astype(np.float32)
                   for i in range(bold.shape[2])]
            outputs['fcd'] = np.array(fcd, dtype=np.float32).T

    return outputs


def evaluate_model(model_outputs, emp_outputs, 
                   metrics=["edge_fc_corr", "node_fc_corr", "fcd_ks"]):
    """
    Evaluate model fit to empirical data using multiple metrics.
    
    Parameters
    ----------
    model_outputs : dict
        Model-derived metrics (keys: 'fc', 'fcd', etc.).
    emp_outputs : dict  
        Empirical data metrics (keys: 'fc', 'fcd', etc.).
    metrics : list, default=["edge_fc_corr", "node_fc_corr", "fcd_ks"]
        Metrics to compute: "edge_fc_corr", "node_fc_corr", "fcd_ks".

    Returns
    -------
    results : dict
        Dictionary containing computed metric values:
        - 'edge_fc_corr': Pearson correlation between edge FC vectors
        - 'node_fc_corr': Pearson correlation between node FC vectors
        - 'fcd_ks': Kolmogorov-Smirnov statistic for FCD distributions
    """
    results = {}
    
    if "edge_fc_corr" in metrics:
        model_edge_fc = calc_edge_fc(model_outputs['fc'], fisher_z=True)
        emp_edge_fc = calc_edge_fc(emp_outputs['fc'], fisher_z=True)
        results['edge_fc_corr'] = np.corrcoef(model_edge_fc, emp_edge_fc)[0, 1]
    
    if "node_fc_corr" in metrics:
        model_node_fc = calc_node_fc(model_outputs['fc'])
        emp_node_fc = calc_node_fc(emp_outputs['fc'])
        results['node_fc_corr'] = np.corrcoef(model_node_fc, emp_node_fc)[0, 1]
    
    if "fcd_ks" in metrics:
        results['fcd_ks'] = ks_2samp(
            model_outputs['fcd'].flatten(), 
            emp_outputs['fcd'].flatten()
        )[0]

    if "cpc1_corr" in metrics:
        model_cpc1 = np.imag(model_outputs['cpcs'][:, 0])
        emp_cpc1 = np.imag(emp_outputs['cpcs'][:, 0])
        results['cpc1_corr'] = np.abs(np.corrcoef(model_cpc1, emp_cpc1)[0, 1])
    
    return results


def filter_bold(bold, fnq, band_freq=(0.01, 0.1), k=2):
    """
    Apply Butterworth bandpass filter to BOLD signal.
    
    Parameters
    ----------
    bold : np.ndarray
        BOLD time series to filter.
    fnq : float
        Nyquist frequency in Hz.
    band_freq : tuple, default=(0.01, 0.1)
        Frequency band (low, high) in Hz.
    k : int, default=2
        Filter order.
    
    Returns
    -------
    bold_filtered : np.ndarray
        Bandpass filtered BOLD signal.
    """
    # Normalize frequency band to Nyquist frequency
    Wn = [band_freq[0] / fnq, band_freq[1] / fnq]
    b, a = butter(k, Wn, btype="bandpass")

    # Z-score and apply zero-phase filter
    bold_z = zscore(bold, axis=1).astype(np.float32)
    bold_filtered = filtfilt(b, a, bold_z, axis=1)

    return bold_filtered


def calc_fc(bold):
    """
    Calculate functional connectivity matrix.
    
    Parameters
    ----------
    bold : np.ndarray
        BOLD time series with shape (n_regions, n_timepoints).
    
    Returns
    -------
    fc_matrix : np.ndarray
        Pearson correlation matrix (n_regions, n_regions).
    """
    bold_z = zscore(bold, axis=1).astype(np.float32)
    fc_matrix = np.corrcoef(bold_z, dtype=np.float32)
    return fc_matrix


def calc_hilbert(bold, fnq, band_freq=(0.01, 0.1), k=2):
    """
    Compute analytic signal using Hilbert transform.
    
    Parameters
    ----------
    bold : np.ndarray
        BOLD time series.
    fnq : float
        Nyquist frequency in Hz.
    band_freq : tuple, default=(0.01, 0.1)
        Frequency band (low, high) in Hz for bandpass filtering.
    k : int, default=2
        Butterworth filter order.
    
    Returns
    -------
    analytic_signal : np.ndarray
        Complex-valued analytic signal.
    """
    bold_filtered = filter_bold(bold, fnq, k=k, band_freq=band_freq)
    return hilbert(bold_filtered, axis=1)


def calc_fcd(bold, fnq, band_freq=(0.04, 0.07), win_len=10, win_step=2,
                        time_chunk_size=100, edge_chunk_size=100_000, metric="phase",
                        verbose=False):
    """
    Calculate FCD using block-windowed synchrony with memory-efficient chunking.

    This implementation uses discrete, overlapping windows of length win_len
    and step win_step. Synchrony is averaged within each window rather than
    smoothed at every timepoint, so the number of output windows is
    approximately (nt_trunc - win_len) // win_step + 1 instead of nt_trunc.
    This brings the method in line with the standard windowed-FCD construction
    while retaining the phase/amplitude synchrony metric and chunked edge/time 
    processing.

    Both time and edges are processed in chunks and row normalization is
    deferred until after accumulation, so the full (n_windows, n_edges)
    synchrony matrix is never held in memory at once.

    Parameters
    ----------
    bold : np.ndarray
        BOLD time series with shape (n_regions, n_timepoints).
    fnq : float
        Nyquist frequency in Hz.
    band_freq : tuple, default=(0.04, 0.07)
        Frequency band (low, high) in Hz for bandpass filtering.
    win_len : int, default=10
        Window length in samples over which synchrony is averaged.
    win_step : int, default=5
        Step size in samples between consecutive window starts. win_step
        < win_len gives overlapping windows; win_step == win_len gives
        non-overlapping windows.
    time_chunk_size : int, default=50
        Number of raw timepoints to process per chunk when computing
        instantaneous synchrony prior to windowing.
    edge_chunk_size : int, default=100_000
        Number of edges to process per chunk. Controls peak memory
        (n_windows * edge_chunk_size * 4 bytes for float32).
    metric : str, default="phase"
        Metric to use: "phase" or "amplitude".
    verbose : bool, default=False
        Print timing information.

    Returns
    -------
    fcd_upper : np.ndarray
        Upper triangular FCD matrix values.
    """
    if win_len < 1:
        raise ValueError("win_len must be greater than 0")
    if win_step < 1:
        raise ValueError("win_step must be greater than 0")
    if win_step > win_len:
        raise ValueError("win_step should not exceed win_len (this would skip timepoints)")

    bold = bold.astype(np.float32, copy=False)
    n_regions, nt = bold.shape

    bold_filtered = filter_bold(bold, fnq, band_freq=band_freq, k=2)
    analytic = hilbert(bold_filtered, axis=1)
    if metric == "amplitude":
        signal = np.abs(analytic)
    elif metric == "phase":
        signal = np.angle(analytic)
    else:
        raise ValueError("Invalid metric. Choose 'amplitude' or 'phase'.")

    signal_trunc = np.ascontiguousarray(signal[:, 9:nt - 9], dtype=np.float32)
    nt_trunc = signal_trunc.shape[1]

    if nt_trunc < win_len:
        raise ValueError(
            f"Truncated time series ({nt_trunc} samples) is shorter than win_len ({win_len})."
        )

    triu_i, triu_j = np.triu_indices(n_regions, k=1)
    n_edges = len(triu_i)

    # Window start indices define the windowed timeline. Each window
    # [w, w + win_len) is averaged into one synchrony vector.
    window_starts = np.arange(0, nt_trunc - win_len + 1, win_step)
    n_windows = len(window_starts)

    # Accumulators only, never the full (n_windows, n_edges) matrix
    fcd_mat = np.zeros((n_windows, n_windows), dtype=np.float32)
    norms_sq = np.zeros(n_windows, dtype=np.float32)

    for e_start in range(0, n_edges, edge_chunk_size):
        e_end = min(e_start + edge_chunk_size, n_edges)
        ei = triu_i[e_start:e_end]
        ej = triu_j[e_start:e_end]
        n_edges_chunk = e_end - e_start

        # Raw instantaneous synchrony for this edge chunk, all timepoints
        synchrony_full = np.empty((nt_trunc, n_edges_chunk), dtype=np.float32)

        for t_start in range(0, nt_trunc, time_chunk_size):
            t_end = min(t_start + time_chunk_size, nt_trunc)
            n_time_chunk = t_end - t_start

            for i in range(n_time_chunk):
                signal_t = signal_trunc[:, t_start + i]
                diff = signal_t[ei] - signal_t[ej]
                synchrony_full[t_start + i, :] = np.cos(diff, out=diff)

        # Average instantaneous synchrony within each block window
        phase_chunk = np.empty((n_windows, n_edges_chunk), dtype=np.float32)
        for w_idx, w_start in enumerate(window_starts):
            phase_chunk[w_idx, :] = synchrony_full[w_start:w_start + win_len, :].mean(axis=0)

        # Accumulate this edge chunk's contribution to the Gram matrix
        # and to each row's squared norm, deferring normalization until
        # all edge chunks have been processed.
        norms_sq += np.sum(phase_chunk ** 2, axis=1)
        fcd_mat += phase_chunk @ phase_chunk.T

    # (a / ||a||) . (b / ||b||) = (a . b) / (||a|| ||b||), applied after
    # accumulating the dot products across all edge chunks.
    norms = np.sqrt(norms_sq)
    norms[norms < 1e-6] = 1.0
    fcd_mat /= np.outer(norms, norms)

    triu_ind = np.triu_indices(fcd_mat.shape[0], k=1)

    return fcd_mat[triu_ind]


def calc_edge_fc(fc, eps=1e-7, fisher_z=False):
    """
    Extract upper triangular edge FC values with optional Fisher Z-transform.
    
    Parameters
    ----------
    fc : np.ndarray
        Functional connectivity matrix (n_regions, n_regions).
    eps : float, default=1e-7
        Small value to avoid arctanh singularities at ±1.
    fisher_z : bool, default=False
        Whether to apply Fisher Z-transformation.
    
    Returns
    -------
    edge_fc : np.ndarray
        Vector of upper triangular FC values.
    """
    triu_i, triu_j = np.triu_indices(fc.shape[0], k=1)
    edge_fc = np.clip(fc[triu_i, triu_j], -1 + eps, 1 - eps)
    
    if fisher_z:
        edge_fc = np.arctanh(edge_fc)

    return edge_fc


def calc_node_fc(fc, eps=1e-7):
    """
    Calculate node-level FC as mean Fisher Z-transformed connectivity.
    
    Parameters
    ----------
    fc : np.ndarray
        Functional connectivity matrix (n_regions, n_regions).
    eps : float, default=1e-7
        Small value to avoid arctanh singularities at ±1.
    
    Returns
    -------
    node_fc : np.ndarray
        Mean Fisher Z-transformed FC for each node.
    """
    # Clip values and exclude diagonal
    fc_clipped = np.clip(fc, -1 + eps, 1 - eps)
    np.fill_diagonal(fc_clipped, np.nan)
    
    # Apply Fisher Z-transform and compute mean
    node_fc = np.nanmean(np.arctanh(fc_clipped), axis=1)
    
    return node_fc

