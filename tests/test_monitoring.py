"""Tests for monitoring service."""

import numpy as np
import pytest

from services.monitoring.src.drift import (
    calculate_js_divergence,
    calculate_kl_divergence,
    calculate_psi,
)


class TestPSICalculation:
    """Tests for PSI calculation."""

    def test_psi_identical_distributions(self):
        """Test PSI is near zero for identical distributions."""
        np.random.seed(42)
        reference = np.random.normal(0, 1, 10000)
        current = np.random.normal(0, 1, 10000)

        psi = calculate_psi(reference, current)

        # PSI should be very small for similar distributions
        assert psi < 0.1

    def test_psi_shifted_distribution(self):
        """Test PSI detects mean shift."""
        np.random.seed(42)
        reference = np.random.normal(0, 1, 10000)
        current = np.random.normal(2, 1, 10000)  # Shifted mean

        psi = calculate_psi(reference, current)

        # PSI should be high for shifted distribution
        assert psi > 0.25

    def test_psi_scaled_distribution(self):
        """Test PSI detects variance change."""
        np.random.seed(42)
        reference = np.random.normal(0, 1, 10000)
        current = np.random.normal(0, 3, 10000)  # Increased variance

        psi = calculate_psi(reference, current)

        # PSI should detect the change
        assert psi > 0.1

    def test_psi_non_negative(self):
        """Test PSI is always non-negative."""
        np.random.seed(42)

        for _ in range(10):
            reference = np.random.exponential(1, 1000)
            current = np.random.exponential(2, 1000)
            psi = calculate_psi(reference, current)
            assert psi >= 0


class TestKLDivergence:
    """Tests for KL divergence calculation."""

    def test_kl_identical_distributions(self):
        """Test KL is near zero for identical distributions."""
        np.random.seed(42)
        reference = np.random.normal(0, 1, 10000)
        current = np.random.normal(0, 1, 10000)

        kl = calculate_kl_divergence(reference, current)

        # KL should be very small for similar distributions
        assert kl < 0.1

    def test_kl_different_distributions(self):
        """Test KL detects distribution difference."""
        np.random.seed(42)
        reference = np.random.normal(0, 1, 10000)
        current = np.random.normal(3, 1, 10000)

        kl = calculate_kl_divergence(reference, current)

        # KL should be higher for different distributions
        assert kl > 0.1

    def test_kl_non_negative(self):
        """Test KL divergence is always non-negative."""
        np.random.seed(42)

        for _ in range(10):
            reference = np.random.uniform(0, 10, 1000)
            current = np.random.uniform(0, 10, 1000)
            kl = calculate_kl_divergence(reference, current)
            assert kl >= 0


class TestJSDivergence:
    """Tests for Jensen-Shannon divergence."""

    def test_js_symmetric(self):
        """Test JS divergence is symmetric."""
        np.random.seed(42)
        dist_a = np.random.normal(0, 1, 1000)
        dist_b = np.random.normal(1, 1, 1000)

        js_ab = calculate_js_divergence(dist_a, dist_b)
        js_ba = calculate_js_divergence(dist_b, dist_a)

        # JS should be symmetric (approximately, due to binning)
        assert abs(js_ab - js_ba) < 0.1

    def test_js_bounded(self):
        """Test JS divergence is bounded [0, 1]."""
        np.random.seed(42)

        for _ in range(10):
            reference = np.random.exponential(1, 1000)
            current = np.random.exponential(5, 1000)
            js = calculate_js_divergence(reference, current)
            assert 0 <= js <= 1

    def test_js_identical_distributions(self):
        """Test JS is near zero for identical distributions."""
        np.random.seed(42)
        reference = np.random.normal(0, 1, 10000)
        current = np.random.normal(0, 1, 10000)

        js = calculate_js_divergence(reference, current)

        assert js < 0.1
