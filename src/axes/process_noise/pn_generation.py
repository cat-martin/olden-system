"""Generate process noise for model simulations."""

import numpy as np

def generate_noise_samples(num_samples, seed):
    """Generate noise samples that are reproducible via seed"""
    if num_samples <= 0:
        raise ValueError("Number of samples to generate for process noise must be positive.")

    rng = np.random.default_rng(seed)
    return rng.standard_normal(num_samples)

def generate_pn():
    pass