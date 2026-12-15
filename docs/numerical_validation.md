# Numerical validation — December 8, 2026

## Completed checks

The formal package runs independently of `l0_prototype`. Nineteen `unittest`
checks passed with Python 3.12.14, NumPy 2.5.3, and
opencv-python-headless 5.0.0.93 (OpenCV reports 5.0.0).

The strongest solver check constructs periodic horizontal/vertical difference
matrices explicitly for tiny images, thresholds their RGB gradients, and solves
the image-update normal equations with `numpy.linalg.solve`. Scalar and varying
penalties agree with the FFT solver to an absolute tolerance of `2e-12` over
multiple continuation iterations. This checks signs, axis orientation, RGB
thresholding, the spectrum, and spatial penalty indexing without reusing FFT
helper functions in the oracle.

Additional checks cover constant and singleton images, exact zero-penalty
identity, scalar/constant-map equality, the gradient-adjoint inner product,
periodic translation equivariance, channel-mean conservation, the recorded
beta schedule, input rejection, exact exterior Euclidean halo distances,
compositing endpoints, filter constants/TV-L1 quantization, and known metric
values. Background measurements exclude mask-crossing and wrap-around edges;
empty regions and zero input gradients have explicit undefined results.

`scripts/smoke.py` ran all eight methods on a 128 × 192 synthetic textured
image. `outputs/synthetic_smoke/` contains an input array, binary mask,
hard/soft protection and penalty arrays, unclipped method outputs, exported
images, a labeled comparison, and `run.json`. The JSON records solver schedules,
settings, input hash, environment, method operation times, and metrics. This is
a wiring/visual diagnostic, not a photograph experiment or method ranking.
Compositing operation times exclude the cached background filter computation.

## Source checks

- [Xu et al. paper](https://lxu.me/mypapers/L0smooth_Siggraph_Asia2011.pdf): equations 6–12, Algorithm 1, and the continuation parameters were inspected.
- [Authors' project](https://jiaya.me/file/archive/projects/L0smoothing/): identifies the downloadable reference package. Direct package download was unavailable in this environment.
- [Mirror of the authors' MATLAB file](https://github.com/sai-bi/ImageSmoothing/blob/master/l0smoothing/L0Smoothing.m): inspected its periodic differences, joint RGB energy, strict threshold, adjoint update, and continuation loop. This is source inspection; MATLAB was not executed and output parity is not claimed.
- [OpenCV bilateral documentation](https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html): the wrapper uses normalized float32 RGB, color sigma in normalized intensity units, spatial sigma in pixels, and explicit `BORDER_REFLECT_101`.
- [OpenCV TV-L1 documentation](https://docs.opencv.org/4.x/d1/d79/group__photo__denoise.html): the wrapper rounds each RGB channel to uint8, denoises it separately, and returns normalized floating values. Fidelity scales the data term; it must not be interpreted as L0 lambda.

The FFT solver starts at `2 * max(penalty)` unless `beta_init` is supplied.
For global L0 this reduces to the original scalar schedule. An explicit common
initial beta is available for comparisons. The synthetic run uses 0.04, doubles
beta while below 100000, and completes 22 iterations. Output arrays remain
unclipped; exported PNGs are clipped and rounded to 8 bits.

## Metric definitions and limits

`measure()` computes RGB MAE/RMSE/maximum change in the subject, eroded subject
interior, a two-sided mask boundary band, background outside a fixed distance,
and the image-border band. Distances are pixel-center Euclidean distances at
the processing resolution. Empty/all-subject masks have no subject boundary.

Background detail is the mean RGB L2 difference across horizontal and vertical
edges with both endpoints in the background region. It also reports the
fraction above a fixed edge threshold. Reduction is `1 - output_mean /
input_mean`; it is undefined when the input has no measured gradient. Negative
reductions are retained. No periodic wrap-around edges enter these metrics.

The background exclusion distance must cover the maximum soft halo in a
comparison, and all methods must use identical metric settings. Region sizes
are saved so empty or tiny regions can be identified. These are editing proxies,
not perceptual quality, contour ground truth, or a combined score. Compositing
retains original subject pixels by construction and can still produce visible
halos. Spatial weighting changes gradient penalties; even zero foreground
penalty does not enforce original subject pixels in the coupled image solve.

Still pending: execution against reference outputs, representative reference
images, review of periodic borders on photographs, fixed SAM inputs and prompts,
scene-separated data, development sweeps and strength matching, frozen
evaluation settings, scene aggregation, failure cases, and the report.
