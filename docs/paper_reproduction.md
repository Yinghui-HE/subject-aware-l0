# Two-dimensional paper reproduction

Run `python scripts/run_paper_reproduction.py` from the repository root.
Use `--output outputs/paper_reference_check_repeat` for a new run.

The input is the basketball photograph in Xu et al. (2011), Figure 7.
The source and reference outputs come from the authors' official companion
website; exact URLs and file hashes are saved in `data/paper_examples/`.
No resize or crop is used. Processing is RGB / 255, periodic differences,
joint RGB thresholding, beta=2*lambda, kappa=2 and beta_max=100000.

| Lambda | Relation | Mean absolute 8-bit error | Maximum error | Equal channels |
| --- | --- | ---: | ---: | ---: |
| 0.005 | Companion website | 0 | 0 | 100% |
| 0.015 | Paper Figure 7 / companion website | 0 | 0 | 100% |
| 0.020 | Companion website | 0 | 0 | 100% |

The comparison is between decoded reference PNG pixels and our clipped,
rounded 8-bit output. The saved float arrays are not compared to MATLAB float
arrays, which are unavailable. This is evidence that the original 2D method
reproduces this published example. It is not proof that all inputs match,
that the nonconvex optimum is global, or that the subject-aware extension wins.
MATLAB itself was not executed; independent dense-system tests provide separate
numerical checks.

Outputs: `outputs/paper_reference_check/` contains float arrays, PNGs,
`figure7_comparison.png`, a three-strength comparison, and `run.json` with
parameters, source hashes, environment and measurements. The report figure
is copied to `report/figures/paper_reproduction.png`.
