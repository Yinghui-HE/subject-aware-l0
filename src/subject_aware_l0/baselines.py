"""Standard filters and a shared foreground/background compositing policy."""


def bilateral(image, *, diameter, sigma_color, sigma_space):
    """Filter float RGB; explicitly define conversion to OpenCV parameter units."""
    raise NotImplementedError("Bilateral baseline and parameter ranges are pending.")


def tvl1_per_channel(image, *, fidelity, iterations):
    """Denoise RGB channels independently; document conversion and fidelity units."""
    raise NotImplementedError("TV-L1 baseline and parameter ranges are pending.")


def composite(original, smoothed, protection):
    """Use the same protection map across all compositing baselines."""
    raise NotImplementedError("Shared compositing baseline is pending.")
