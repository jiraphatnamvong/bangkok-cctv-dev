# Labels — accuracy check for the vehicle counts

* `label_sample.csv` — 40 usable images drawn at random (seed 1): 24 day, 8 twilight, 8 night, from 33 cameras.
* `manual_counts.csv` — counts by eye on each image (2x upscaled), one annotator, 18 Nov 2026.
  * `car` = cars, pickups, vans, taxis, tuk-tuks · `two_wheeler` = motorbikes and bicycles (rider + bike = 1)
    · `heavy` = buses and trucks. Parked vehicles on the carriageway count; people on footpaths do not.
  * Dense far-away queues (rows 6, 8) are rough; image 26 is a corrupted frame and is excluded.
* Teammates: add your own ~30 images with the same columns (`label_idx` = a new row in `label_sample.csv`),
  so the accuracy table in notebook 02 covers more cameras and gets a second annotator.

## Wet-road check

* `wet_sample.csv` — 36 usable frames, 12 from each band of the CLIP wet score, shuffled so the labeller can't see the score.
* `wet_manual.csv` — `wet` = 1 if the road looks wet or it is raining (puddles, shine, rain haze), labelled blind, 18 Nov 2026.
