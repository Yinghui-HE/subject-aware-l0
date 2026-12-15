# Rubric coverage

Reviewed December 15, 2026 against the supplied **CS283 Final Project Rubric
v0.7 (October 21, 2021)** and the current **Final Project Information and
Curated Topics** document. This is a coverage check, not a predicted grade.

| Assessment | Weight | Report/code evidence | Remaining limitation |
| --- | --- | --- | --- |
| Course knowledge: related solutions | 20% of 60% | Section 2 compares historical bilateral, WLS, TV and L0; Section 3 distinguishes the implemented TV-L1 baseline | A focused historical review, not an exhaustive survey |
| Course knowledge: demonstrated correctness | 40% of 60% | Sections 3 and 5.1–5.2: objective, threshold derivation, FFT solve, independent dense oracle, exact author-image comparison | One published image at three strengths; no claim of global optimality |
| Course knowledge: implementation | 40% of 60% | NumPy L0 solver, weighting, six methods, fixed sketch renderer; 44 passing tests | SAM masks are supplied; original MATLAB is not executed |
| Communication: structure | 60% of 20% | Introduction, Methods, Results, Conclusion, References plus evaluation and discussion; ICCV 2017 LaTeX | Final proofreading cannot guarantee a rubric score |
| Communication: figures | 20% of 20% | Four tables, nine figures; reproduction, six-method comparisons, selected crops, diagnostics, sketches and image inventory | Full panels are best inspected in the online galleries |
| Communication: reproducibility | 20% of 20% | Section 8, README, released inputs/masks, configs, measurements, hashes, commands, online galleries | Environment/platform differences may affect floating-point details |
| Research: opportunity | 30% of 20% | Section 1: control person simplification at matched background strength, with boundary/mask costs | Application-specific adaptation, not claimed as an entirely new solver |
| Research: experiments | 40% of 20% | 20 images/16 groups, two matched targets, foreground sweeps, mask perturbations, sketches and detector sensitivity | Selected, climbing-heavy data; different support at the two targets |
| Research: critical discussion | 30% of 20% | Sections 5.6–7: expected protection, composite control, metric limits, shared-mask bias, selection and scale effects, future experiments | No independent contour ground truth or human preference study |

## Review checks

- Re-ran all 44 tests successfully; full-schedule FFT/dense maximum absolute
  difference remains 1.034e-11.
- Re-ran the author basketball example at lambda 0.005, 0.015 and 0.02;
  decoded 8-bit mean and maximum pixel errors remain zero at all three strengths.
- Checked reported main table values against `experiments/summary_20.csv`.
- Clarified that gradient reduction measures mean magnitude, not the count of
  deleted edges. Sketch edge density is a separate statistic.
- Clarified that lambda_fg=0.004 and lambda_bg=0.02 is an example at rho=0.2;
  matched evaluations use calibrated per-image background strengths.
- Replaced the claim of a uniform degree of global smoothing with a uniform
  penalty, and distinguished TV-L1 fidelity from classical squared-fidelity TV.
- Retained substantive limitations while shortening repeated discussion.
- Added direct online gallery links and concise installation/test instructions
  to the report. No experimental parameters or recorded results were changed.

## Submission requirements

The current course document requires **a PDF report by 2pm on Tuesday,
December 15, 2026**, plus code/data as a ZIP or a project/repository hyperlink.
The PDF contains the public GitHub link. The report uses the required ICCV 2017
LaTeX template and includes every required section. The independent-project
instruction means the partner contribution section in the older generic rubric
is not applicable here. The professor's requested image diversity is addressed
with 20 photographs spanning climbing, skiing and mountain biking, while the
remaining sampling imbalance is disclosed.

The rubric does not require every original application or diagram to be
reproduced. The original 2D solver and published basketball output satisfy the
chosen reproduction scope; sketches are a documented application extension.
Canvas submission remains a separate user action.
