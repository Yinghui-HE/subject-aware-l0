# Photo pool

The inventory lists 51 source exports representing 44 eligible candidate frames.
Repeated exports and frames from the same scene are not independent examples.

`originals/` contains unmodified uploaded/source bytes; `prepared/` contains oriented
RGB PNG copies with only verified screenshot bars removed. No sharpening or
relighting is applied. The runner creates a working image with maximum side 640.
The contact sheet shows the current candidate frames; source names and crop/hash
provenance are in `inventory.csv`. Names are recorded in `data/photo_names.csv`.

The authoritative formal selection is `data/manifest.csv`: nine photographs,
reviewed person masks and recorded prompts in `data/final/`, tracked for reproduction.
The larger candidate pool and exploratory outputs are excluded from Git.
