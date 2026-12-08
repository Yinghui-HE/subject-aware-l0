"""Fixed mask -> protection map -> spatial gradient-count penalty."""


def protection_map(mask, *, mode, radius_px=16):
    """Return H×W protection in [0, 1]; 1 protects the subject.

    TODO: hard binary mask and soft exterior distance halo. Define radius at
    the processing resolution. Add a boundary variant only if it is distinct.
    """
    raise NotImplementedError("Protection maps are not implemented in the formal project.")


def penalty_map(protection, *, lambda_foreground, lambda_background):
    """Return lambda_bg * (1 - protection) + lambda_fg * protection."""
    raise NotImplementedError("Penalty construction and validation are pending.")
