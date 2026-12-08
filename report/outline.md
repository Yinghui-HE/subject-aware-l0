# Subject-aware L0 smoothing for sports photographs

Yinghui (Linda) He

Status: research report outline.

## 1. Introduction

- The tradeoff between simplifying textured sports backgrounds and preserving athletes/equipment.
- Research question and scope; no claim that spatially weighted L0 is new to the literature.

## 2. Original paper and reproduction

- Xu et al., Image Smoothing via L0 Gradient Minimization (2011).
- Original objective, alternating updates, FFT solution, and parameter schedule.
- Reference implementation checks, representative reproduction figures, numerical checks, and boundary behavior.

## 3. Extension

- Fixed SAM masks and manual review procedure.
- Hard/soft protection maps, the spatially weighted objective, and optimization.
- Figure: input image, mask, protection map, and penalty map.
- If a boundary band is included, explain its substantive difference from the soft variant.

## 4. Experimental setup

- Data sources, scene counts, development/evaluation split, and processing resolution.
- Methods and fair comparison using shared masks.
- Parameter sweeps, freezing rules, and background-strength matching.
- Metric definitions, region definitions, and limitations.

## 5. Results

- Plot: subject deviation versus background simplification.
- Table: quantitative results aggregated by scene.
- Figures: 3–4 representative examples with close-ups of contours, hands, feet, and equipment.
- Analysis: soft versus hard protection; integrated optimization versus compositing.

## 6. Failure cases and limitations

- Missed mask regions, thin structures, contact regions, and boundary artifacts.
- Periodic boundaries, excessive smoothing, and cases with little benefit from the extension.
- Metrics are not ground-truth editing quality; zero subject deviation alone does not determine quality.
- Dataset size, scene correlations, and limitations of per-channel TV-L1.

## 7. Conclusion and reproducibility

- Answer the research question using observed results, including comparable performance or no advantage where applicable.
- Reproduction commands, actual dependency versions, data/masks/configurations, and release checklist.

## References

- Xu, L., Lu, C., Xu, Y., and Jia, J. Image Smoothing via L0 Gradient Minimization.
  ACM TOG 30(6), Article 174, 2011. DOI: 10.1145/2024156.2024208.
- TODO: add the SAM, OpenCV, and reference implementation sources actually used.
