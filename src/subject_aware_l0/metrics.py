"""Complementary proxies, not ground-truth editing quality scores."""


def measure(original, output, *, mask, settings):
    """TODO: subject deviation, background detail reduction, boundary diagnostics.

    Define regions/normalization on development scenes; handle empty regions.
    Keep image and scene IDs when writing measurements. SAM boundary agreement
    must not be presented as ground-truth contour accuracy.
    """
    raise NotImplementedError("Evaluation definitions and implementation are pending.")
