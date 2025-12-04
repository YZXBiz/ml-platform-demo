"""Drift detection algorithms.

Implements:
- PSI (Population Stability Index) for distribution shift
- KL Divergence for probability distribution comparison
"""

import numpy as np


def calculate_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    epsilon: float = 1e-10,
) -> float:
    """Calculate Population Stability Index (PSI).

    PSI measures the shift in distribution between reference and current data.

    Interpretation:
    - PSI < 0.1: No significant change
    - 0.1 <= PSI < 0.25: Moderate change, monitor closely
    - PSI >= 0.25: Significant change, action required

    Args:
        reference: Reference distribution values
        current: Current distribution values
        n_bins: Number of bins for histogram
        epsilon: Small value to avoid division by zero

    Returns:
        PSI score
    """
    # Create bins based on reference distribution
    bins = np.percentile(reference, np.linspace(0, 100, n_bins + 1))
    bins[0] = -np.inf
    bins[-1] = np.inf

    # Calculate proportions in each bin
    ref_counts = np.histogram(reference, bins=bins)[0]
    cur_counts = np.histogram(current, bins=bins)[0]

    ref_proportions = ref_counts / len(reference) + epsilon
    cur_proportions = cur_counts / len(current) + epsilon

    # Calculate PSI
    psi = np.sum((cur_proportions - ref_proportions) * np.log(cur_proportions / ref_proportions))

    return float(psi)


def calculate_kl_divergence(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    epsilon: float = 1e-10,
) -> float:
    """Calculate KL Divergence between distributions.

    KL(P||Q) measures how much distribution Q differs from reference P.

    Args:
        reference: Reference distribution values (P)
        current: Current distribution values (Q)
        n_bins: Number of bins for histogram
        epsilon: Small value to avoid log(0)

    Returns:
        KL divergence score
    """
    # Create bins based on combined data range
    all_data = np.concatenate([reference, current])
    bins = np.linspace(np.min(all_data), np.max(all_data), n_bins + 1)

    # Calculate normalized histograms
    ref_hist = np.histogram(reference, bins=bins, density=True)[0] + epsilon
    cur_hist = np.histogram(current, bins=bins, density=True)[0] + epsilon

    # Normalize to probability distributions
    ref_prob = ref_hist / ref_hist.sum()
    cur_prob = cur_hist / cur_hist.sum()

    # Calculate KL divergence: sum(P * log(P/Q))
    kl_div = np.sum(ref_prob * np.log(ref_prob / cur_prob))

    return float(kl_div)


def calculate_js_divergence(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Calculate Jensen-Shannon Divergence (symmetric KL).

    JS divergence is symmetric and bounded [0, 1].

    Args:
        reference: Reference distribution values
        current: Current distribution values
        n_bins: Number of bins

    Returns:
        JS divergence score
    """
    epsilon = 1e-10

    all_data = np.concatenate([reference, current])
    bins = np.linspace(np.min(all_data), np.max(all_data), n_bins + 1)

    ref_hist = np.histogram(reference, bins=bins, density=True)[0] + epsilon
    cur_hist = np.histogram(current, bins=bins, density=True)[0] + epsilon

    ref_prob = ref_hist / ref_hist.sum()
    cur_prob = cur_hist / cur_hist.sum()

    # M is the average distribution
    m_prob = (ref_prob + cur_prob) / 2

    # JS = 0.5 * KL(P||M) + 0.5 * KL(Q||M)
    kl_pm = np.sum(ref_prob * np.log(ref_prob / m_prob))
    kl_qm = np.sum(cur_prob * np.log(cur_prob / m_prob))

    js_div = 0.5 * kl_pm + 0.5 * kl_qm

    return float(js_div)
