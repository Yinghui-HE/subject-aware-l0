"""Generate editing masks once; inspect and freeze before smoothing comparisons."""


def generate_mask(image, *, prompts, checkpoint):
    """TODO: pretrained SAM, no training; return mask and reproducible metadata.

    Record model/checkpoint, prompt coordinates and processing resolution.
    Record manual mask review separately from the model score.
    """
    raise NotImplementedError("Formal SAM mask preparation is pending.")
