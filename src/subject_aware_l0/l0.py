"""Original and spatially weighted L0. Do not import prototype code implicitly."""


def smooth(image, penalty, *, kappa=2.0, beta_max=1e5):
    """Smooth float RGB [0, 1] using a scalar or H×W gradient-count penalty.

    TODO: implement and validate against the paper/reference; document beta
    initialization, RGB joint thresholding and periodic FFT boundaries.
    Return unclipped floating output; clip/quantize only when exporting images.
    """
    raise NotImplementedError("L0 implementation and reference validation are pending.")
