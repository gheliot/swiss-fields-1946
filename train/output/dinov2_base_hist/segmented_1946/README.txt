Segmented fields — visual check of the model on 1946 imagery
==============================================================
Model: best.pt (epoch 20; trained on modern SWISSIMAGE tiles turned into 1946-style greyscale only).
Tiles: 15 tiles from the TEST split (never seen in training), 512 m x 512 m at 1 m/px, LV95.

Each PNG has two rows:
  Row 1 (1946)   left: SWISSIMAGE HIST 1946 input
                 middle: predicted parcels on the 1946 image (yellow outlines; green = field, magenta = hedge)
                 right: predicted instances, one random colour per parcel
  Row 2 (today)  left: modern image converted to greyscale (same place)
                 middle: predicted parcels on the modern image
                 right: 2025 reference parcels from the agricultural land-use data (what the model was trained to find)
The 2025 reference parcels are NOT the truth for 1946: the landscape changed (land consolidation, building).
Row 2 tells you how good the model is where we know the answer; row 1 is the actual 1946 result.

{tile_id}_1946_pred.tif: predicted parcels on 1946 as a georeferenced instance map (0 = no parcel) for QGIS.
