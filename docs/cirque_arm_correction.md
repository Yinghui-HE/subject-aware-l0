# Cirque du Soleil: fixed mask

The final mask combines the prompted SAM body mask with a bounded manual polygon covering the extended sleeve, forearm, wrist and visible hand. The polygon adds 549 processed pixels. Source-resolution vertices, interpolation, parent-mask hash and final-mask hash are recorded in `data/final/outdoor_cirque_du_soleil_01/metadata.json`.

The original photograph is unchanged. All methods and evaluation regions use the same corrected mask. Thin finger, hair and rock-contact boundaries remain uncertain; the mask is an editing input rather than ground truth. The formal evaluation is rerun from these frozen inputs.
