# Subject aware L0 smoothing for climbing and skiing photographs

Yinghui (Linda) He — Proposal update — November 19, 2026

## Scope and research question

I will pursue Xu et al., “Image Smoothing via L0 Gradient Minimization” (SIGGRAPH Asia, 2011). I will implement and validate the original algorithm, reproduce representative results, and investigate whether spatially varying smoothing can simplify textured sports backgrounds while preserving the athlete, equipment, and nearby contours. The main question is whether an integrated spatially weighted optimization offers a better preservation–simplification tradeoff than uniform smoothing or simple foreground/background compositing.

## Method

The original objective penalizes image reconstruction error and the number of nonzero gradients. My extension will replace the global gradient-count penalty with a fixed spatial weight map: smaller penalties in the protected subject region and larger penalties in the background. I will use the original alternating gradient-thresholding and FFT image-update framework, with spatially varying thresholds. I will compare a binary protection map against a distance-based soft transition and, if informative, an additional boundary protection band. I do not claim that weighted L0 regularization is new to the literature.

Following your suggestion, I will use pretrained Segment Anything with point or box prompts to generate subject masks, inspect the masks, and keep them fixed across comparisons. The segmentation model will not be trained. These masks are editing inputs rather than ground-truth annotations. Missed hands, shoes, or equipment will be documented as limitations. Extra equipment prompts are optional, rather than a separate automatic detection task.

## Baselines and evaluation

I will compare global L0; spatially weighted L0 with hard and soft protection; a compositing baseline using original subject pixels and a globally smoothed background; bilateral filtering using cv2.bilateralFilter; and TV-L1 denoising using cv2.denoise_TVL1. My current TV-L1 prototype processes RGB channels independently, which I will state explicitly. For a fairness check, I will also consider applying the same protection/compositing policy to the standard filters so that improvements are not attributed solely to access to a subject mask.

I will examine parameter sweeps rather than compare arbitrary default strengths. Evaluation will report subject-region change, background detail/edge reduction, and enlarged views of contours, contact regions, and thin structures. Where feasible, I will compare methods at similar background simplification levels. These measurements are complementary proxies, not ground truth for an ideal edited image: preserving every subject pixel or deleting all background gradients is not sufficient evidence of quality. I will include boundary artifacts, missed mask regions, and cases where the extension offers little benefit.

## Data and current progress

An exploratory prototype has run SAM and eight comparison views on nine existing climbing photographs. The current settings are not strength-matched, and the results do not yet establish that one method is superior. Closely related photographs will be treated as the same scene/session rather than independent examples. I plan to use approximately 15–25 existing photographs if sufficiently varied images are available, including skiing photographs where available, and separate parameter-development scenes from final evaluation scenes. No new dense labels or pose-keypoint annotations are planned.

## Validation and deliverables

Before the main experiments, I will check the original L0 implementation against the paper and available reference results, including its parameter schedule and FFT boundary conventions. I will retain basic numerical checks and explicitly examine border effects from periodic boundaries. The deliverables will be reproducible code, saved inputs/masks/weight maps/configurations, qualitative comparisons, quantitative tradeoff plots, and the final report. Pose estimation, center-of-mass estimation, and route analysis are outside the core scope. Video processing and automatic parameter selection are also outside the planned scope.

## Reference

Xu, L., Lu, C., Xu, Y., and Jia, J. Image Smoothing via L0 Gradient Minimization. ACM Transactions on Graphics 30(6), Article 174, 2011. doi:10.1145/2024156.2024208.
