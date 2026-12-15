# Sports pencil sketches

This application follows the idea in Xu et al. (2011), Section 4.2 / Figure 13:
smooth, extract edges, then draw short tangent-aligned strokes with darkness
proportional to edge magnitude. It is a conceptual reproduction on new data,
not a pixel reproduction of the paper's artistic images.

## Reproduce

First regenerate calibrated smoothing arrays using the commands in the README.
Then, from the repository root:

```sh
python experiments/sketch.py
python experiments/sketch_figures.py
```

Open `experiments/sketch_results/gallery/index.html`. The repository includes the
37 comparison panels, metrics, protocol, and figure-selection record. Individual
full-resolution edges and sketches are regenerated under the ignored `renders/`
folder. `--results` and `--output` can select alternative folders for the runner;
the figure script uses the default output folder.

## Shared settings

- Input: existing selected float outputs, clipped to [0,1], converted by OpenCV
  RGB2GRAY, rounded to uint8 for Canny. No new smoothing calibration or tuning.
- Canny: 60/120, aperture 3, L2 gradient. Sensitivity: 30/60 and 90/180.
- Sobel: 3x3, scale 1/8 on float grayscale. Stroke direction is gradient angle
  plus pi/2. Length 5 px; darkness min(gradient magnitude / 0.25, 1).
- Sampling probability .55, Gaussian position jitter SD .5 px, angular jitter
  SD .12 radians. Seed 2831; identical per-pixel random fields for every method.
- These rendering parameters are explicit project choices: the paper does not
  supply every numerical parameter necessary for identical rendering.

## Evaluation and interpretation

All 20 images / 16 scene groups enter the 50% background-gradient target.
The 70% target uses the 17 images / 15 groups on which all six methods match.
The raw-image control plus six methods gives 259 rendered sketches. Three
Canny settings give 777 image/method/target/detector measurements. Different
supports mean the two target aggregates are not a paired strength sweep.

`edge_density.csv` measures binary edge pixels divided by region pixels before
random stroke rendering. Regions are the person mask, outside within 16 px,
and outside beyond 32 px; an 8-pixel image border is excluded. `summary.csv`
averages images within scene and then scenes equally. These densities do not
measure contour correctness, stroke darkness, pose understanding, or preference.

At the 50% target, person densities are 21.35% raw, 17.10% global L0, 20.68%
hard, 20.52% soft, and 21.34% composite. L0 distant-background density is about
10.40%, versus 17.52% raw. Soft near-background density is 11.09%, versus
9.48% hard. Hard/soft person density exceeds global, and soft near-background
density exceeds hard, at all three thresholds and both targets in these data.

Bilateral has lower distant density (8.46%) than global L0 (10.41%) at the same
50% gradient target. Gradient matching therefore does not match final sketch
complexity. TV-L1 at the current strong setting removes much of the person in
Whiskey Rail and indoor blue; this is an operating-point limitation, not a claim
that every TV-based sketch is inferior. Hard and soft can look nearly identical:
their person penalties are equal, and their difference is mainly exterior.
Composite copies person RGB, but detector neighborhoods and hysteresis can still
change edge pixels around a mask boundary.

Whiskey Rail and Throng show readable simplification of rock texture. Ski 02
has an already uniform background and smaller differences. Ski 01 and Whistler
helmet/shoulder crops illustrate person-detail retention and the additional
nearby texture retained by soft weighting and composite. Examples were
selected visually for explanation; all eligible images stay in the aggregates
and gallery. Figure selection is recorded in `figure_selection.json`.

Potential applications include route illustrations, trip posters, and movement
diagrams. Instructional use would require preserving contact points/equipment
and evaluating readability with annotations or people. Low-contrast edges,
mask omissions, and stochastic stroke appearance remain limitations.
