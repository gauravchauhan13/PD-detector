import numpy as np
import pytest

from finger_tapping.filters import filter_signal


@pytest.mark.parametrize("method", ["moving_average", "savgol", "butterworth"])
def test_supported_filters_preserve_length_and_reduce_noise(method: str) -> None:
    rng = np.random.default_rng(42)
    clean = np.sin(np.linspace(0, 8 * np.pi, 101))
    noisy = clean + rng.normal(0, 0.4, len(clean))

    filtered = filter_signal(noisy, method=method, window=5, sample_rate_hz=30.0)

    assert len(filtered) == len(noisy)
    assert np.std(filtered - clean) < np.std(noisy - clean)
