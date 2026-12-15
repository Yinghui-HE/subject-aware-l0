# Original global L0: implementation and validation

Updated December 9, 2026.

## Scope and implementation

The current working copy preserves the existing uncommitted numerical package
from the desktop repository. This pass reviews that implementation, adds the
original default penalty, documents the original schedule, adds seven focused
test methods, and adds a reproducible single-photograph demo. It does not extend
the subject-aware methods or claim their photograph evaluation is complete.

`smooth(image, penalty=0.02)` implements the original scalar algorithm when
`penalty` is scalar and `beta_init` is unset. Inputs are floating-point RGB in
[0, 1]. Outputs are unclipped float64 arrays, independent of the input storage.

The objective combines squared RGB reconstruction error with lambda times the
number of pixels with a nonzero joint spatial/color gradient. Half-quadratic
splitting alternates joint gradient thresholding and a quadratic image solve.
Periodic forward differences include last-to-first edges. The FFT denominator
is the spectrum of the periodic difference normal operator. Beta starts at
2 * lambda, doubles by default, and runs while below 100000. At lambda=0.02
there are 22 iterations. A zero penalty returns an exact copy without iteration.

The reference MATLAB source uses a strict '<' threshold; paper equation 12 uses
'<=' instead. Both choices minimize the auxiliary subproblem at exact equality.
This implementation follows the MATLAB tie convention and tests that case.
The method approximates a nonconvex objective, with no global-optimum guarantee.

## Numerical evidence

Command from the repository root, using an environment containing NumPy/OpenCV:

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```

All **26 test methods passed** (19 existing and 7 added in this pass). Nine
full-schedule comparisons use 3x5, 4x3, and 5x5 RGB images and lambda values
0.005, 0.02, and 0.08. The oracle constructs periodic difference matrices
explicitly and uses `numpy.linalg.solve`, without FFT or production helper
functions. Maximum absolute output difference was **1.034e-11**. The absolute
test tolerance is 2e-10 with zero relative tolerance; high final beta values
make the normal systems less well-conditioned.

Additional original-solver checks cover slower continuation (kappa=1.5), a
known all-gradients-removed quadratic update, an exact threshold tie, transpose
and RGB channel permutation, float32 input immutability, and the exact default
beta sequence. Existing checks cover constants, singleton dimensions, the
gradient-adjoint identity, joint RGB thresholds, scalar/map equivalence,
translation equivariance, channel-mean conservation, and input rejection.

## Exploratory photograph

Input: IMG_0933.png, an existing cropped climbing photograph. It is not a
reference-paper image or an independent evaluation scene. The processed input
is 512x288 RGB, resized with OpenCV INTER_AREA. Save the processed PNG to rerun
the demo without relying on an external directory structure.

Input-file SHA-256:
`29f31a475507ba3093d3990c98fc1fd944089ea5c375b6309b24710b86536982`.

| Lambda | Iterations | Mean RGB gradient magnitude, excluding wrap edges |
| --- | --- | --- |
| Original | - | 0.075036 |
| 0.005 | 24 | 0.052336 |
| 0.02 | 22 | 0.033410 |
| 0.08 | 20 | 0.013181 |

All outputs were finite; channel-mean errors were below 1.7e-13. These gradient
statistics describe this one image and are not a perceptual quality score or
proof of monotonic behavior on all inputs. Visual review shows increasing
removal of rock and foliage texture, with increasing loss of subject detail.
Rerunning lambda=0.02 from the saved processed input PNG produced a bit-identical
unclipped output array, checking the saved-input reproduction path.

Saved locally under `outputs/original_l0_photo_validation/`: processed input,
unclipped arrays, PNG exports, `comparison.png`, border diagnostic strips, and
`run.json` with hashes, settings, timings, and environment metadata. Photos and
outputs remain ignored by Git. Reproduction command:

```sh
python scripts/run_global_l0.py /path/to/IMG_0933.png \
  --output outputs/original_l0_photo_validation \
  --max-side 512 --lambdas 0.005 0.02 0.08 --padding 32
```

An existing output directory causes a failure rather than overwrite.

## Border sensitivity

The diagnostic compares the original periodic solve with a periodic solve on
an image reflect-padded by 32 pixels and cropped back. It does not change the
primary algorithm or establish that padding is more correct. Border strips
show the top and bottom eight rows enlarged; displayed differences are
amplified by 10. At lambda=0.02, mean absolute difference is **0.012159** in
the outer eight-pixel border band and **0.002279** in the interior. Both values
use normalized RGB. Border effects are material and should be documented and
checked on the eventual dataset rather than silently removed.

## Source checks and limits

- [Authors' project page](https://www.cse.cuhk.edu.hk/~leojia/projects/L0smoothing/).
- [Paper](https://www.cse.cuhk.edu.hk/~leojia/papers/L0smooth_Siggraph_Asia2011.pdf): equations 6-12, Algorithm 1, and section 3 parameter settings.
- [Mirror of the attributed 2011 MATLAB source](https://github.com/sai-bi/ImageSmoothing/blob/master/l0smoothing/L0Smoothing.m): source-level check of periodic differences, threshold convention, adjoint update, and continuation. This was the initial source check. The official archive has since been downloaded successfully from the author archive linked below.

Numerical correctness and one-photograph operation are checked. **Execution of
the authors' MATLAB code and unquantized output parity are not checked**; MATLAB/Octave is
unavailable. The basketball example has now been reproduced against three author-published
8-bit PNGs; see [paper_reproduction.md](paper_reproduction.md).
Independent dense solves validate the numerical solver, not paper-image
reproduction or ideal image-editing quality. The earlier synthetic validation
note records the broader package state as of December 8.

## Official source archive

The [author archive](https://jiaya.me/file/archive/projects/L0smoothing/L0smoothing.zip)
was downloaded and its MATLAB solver inspected. Executing that solver and
comparing unquantized output arrays remain pending. Published PNG comparison
is now recorded in [paper_reproduction.md](paper_reproduction.md).
