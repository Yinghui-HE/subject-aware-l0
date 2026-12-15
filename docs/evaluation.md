# Nine-image evaluation

## Fixed data

`data/manifest.csv` is authoritative. The selected nine span five climbing,
three skiing, and one mountain-biking photograph. Development has four images
in four groups; evaluation has five images in three groups. Ski 01/02/07 share a
conservative scene label because exact sessions are unknown. Prior exploration
of climbing photos prevents calling this a pristine unseen test set.

Masks include the main person and worn gear, but not skis, poles, bicycles or
bystanders. Three crop-based SAM refinements were retained (MTB, Ski 01, Ski 07).
Enclosed holes of at most 25 pixels were filled in the selected desert-climbing image;
The extended Cirque arm was added with a bounded source-resolution polygon (549 processed pixels); Ski 02 had two bounded ski-tip removals. Metadata preserves prompts, hashes,
parent provenance and edit coordinates. Hair, contact points and thin boundaries
remain uncertain. Mask metrics are not an independent segmentation benchmark.


## Matching protocol

`configs/evaluation.json` contains all numerical settings. We measure background
RGB-gradient reduction outside a shared 32-pixel person exclusion. For targets
0.50 and 0.70, select by absolute background-target gap only. Up to four geometric
midpoint evaluations refine a parameter bracket when the nearest gap exceeds
0.01. Do not extrapolate beyond the grid. A result is matched only within 0.05;
subject MAE and visual preference do not select strengths. Grids and this rule
were fixed after the coarse development run and before evaluation.

The foreground/background penalty ratio 0.05 and soft radius 16 pixels are pilot
defaults, not an evaluation-set optimum. Development ablations cover ratios
0/0.05/0.2 and radii 0/8/16/32 at background lambda 0.02. Zero radius means hard
protection. The 48 ablations are descriptive; lower person error alone cannot
choose perceptually optimal protection.

For each target, use only images where all six methods match. Average images
within scene, then give scenes equal weight. Shared support differs between
50% and 70%, so the table columns are not the same population.

## Recorded results

589 measured parameter outputs = 541 core outputs + 48 development ablations.
There are 108 image/method/target selections. Development matches 47/48;
evaluation matches 54/60. These counts include repeated selections of a grid
candidate when applicable; they do not mean 108 independent photographs.

| Method | Person MAE, 50% | Person MAE, 70% |
| --- | ---: | ---: |
| Global L0 | 0.0333 | 0.0583 |
| Hard L0 | 0.0141 | 0.0269 |
| Soft L0 | 0.0097 | 0.0198 |
| Composite L0 | 0 | 0 |
| Bilateral | 0.0383 | 0.0651 |
| TV-L1 | 0.0174 | 0.0372 |

50% uses five evaluation images/three scenes; 70% uses three images/two scenes.
Unmatched 70% selections are indoor TV-L1 (development), Cirque TV-L1, and all
methods except TV-L1 on Ski 02. At the maximum tested lambda 0.05, Ski 02 L0
reaches about 46.5% background reduction. This is a range limitation, not proof
that higher reductions are impossible.

Spatial protection reduces measured person alteration. Composite person error
is zero by construction; at 50%, its boundary MAE (0.0048) is also lower than
soft L0 (0.0157). No overall advantage over compositing is established. Visual
crops show different textures despite similar reduction values; global smoothing
can produce a desirable stylization. Mask uncertainty, a small partly explored
sample, periodic/reflected boundary differences and quantized per-channel TV-L1
limit interpretation. There is no ground-truth quality metric or user study.

## Reproduction

Run the four commands in the root README, using the supplied fixed masks.
Recorded experiment environment: Python 3.12.14, NumPy 2.5.3, OpenCV 5.0.0.
Exact run/config/source hashes and per-image settings are in each run's `run.json`
and `results.json`. Only selected arrays are retained; every tested parameter
and metric is recorded, and the grid is reproducible from the inputs.

For a compact Git result record, see `data/evaluation_results/`. Full arrays,
PNGs and the review gallery are generated under `outputs/` and are not tracked.

Both splits were rerun from the nine frozen inputs. All image/mask hashes were verified, and all eight unchanged images reproduce the previous selected arrays exactly. A separate recomputation checks the corrected Cirque image at the 50% target. See `data/evaluation_results/verification.json`.
