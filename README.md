# SLICKWATCH — Marine Oil Spill Detection using AIS + Satellite Data

A first-year CSE mini-project: detects potential marine oil spills by combining
two independent signals, then cross-checking them against each other.

1. **AIS (Automatic Identification System) analysis** — looks for suspicious
   vessel behaviour: a ship's transponder "going dark" for a long gap (illegal
   discharge is often timed with this), or a ship loitering/drifting at very
   low speed for an unusual duration (possible tank-cleaning / bilge dumping).
2. **Satellite / SAR image analysis** — oil dampens small capillary waves on
   the sea surface, so in radar (SAR) or optical satellite images an oil
   slick shows up as a dark, smooth, elongated patch compared to the rougher
   surrounding water. We detect this using classical image processing:
   Otsu thresholding → morphological cleanup → contour/shape filtering →
   land-masking.
3. **Correlation** — matches a detected slick's location to nearby vessels
   (by distance), so you get a shortlist of "suspect" ships.

This uses **classical, explainable techniques** rather than a deep learning
black box — realistic to build in one night, and much easier to defend in a
viva ("why did it flag this region?" → "it's dark, elongated, and above the
minimum area threshold, here's the math").

---

## 1. Project structure

```
oil_spill_project/
├── backend/
│   ├── app.py                  Flask API — all the detection logic
│   ├── requirements.txt
│   └── sample_data/
│       ├── ais_sample.csv       synthetic AIS tracks (4 vessels, includes
│       │                        one AIS-gap vessel + one loitering vessel)
│       ├── sample_sar_image.png synthetic SAR-style image with a simulated
│       │                        oil slick near the suspicious vessels
│       ├── gen_ais.py           script that generated the sample CSV
│       └── gen_image.py         script that generated the sample image
└── frontend/
    ├── index.html               dashboard UI
    ├── style.css
    └── script.js                calls the backend API, renders map + panels
```

## 2. Setup (do this first, takes ~3 minutes)

You need Python 3.9+ installed.

```bash
cd backend
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Run it

**Terminal 1 — start the backend:**
```bash
cd backend
python3 app.py
```
It should print `Running on http://127.0.0.1:5000`. Leave this running.

**Terminal 2 (or just double-click) — open the frontend:**
Open `frontend/index.html` directly in your browser (Chrome/Edge/Firefox).
No build step needed — it's plain HTML/CSS/JS.

> If the top-right status chip says "backend offline", make sure app.py is
> still running and that you opened index.html as a normal file (not through
> another server that blocks localhost calls).

## 4. Using the dashboard

1. Click **"Analyze vessel behaviour"** (left panel) — uses the bundled
   sample AIS data if you don't upload your own CSV. Watch the map draw
   4 vessel tracks and the right-side "Vessel risk board" populate.
2. Click **"Scan for slicks"** — uses the bundled sample satellite image if
   you don't upload your own. You'll see the annotated image with a red box
   around the detected slick, plus the "Spill detections" panel.
3. Click **"Correlate spill ↔ vessels"** — matches the detected slick's
   location to nearby vessels within 25 km, ranked by risk score. This is
   your "who's the likely source" output.

To test with your own data, upload a CSV with columns
`mmsi,timestamp,lat,lon,speed,course` and/or any grayscale-ish image.

## 5. How the detection actually works (for your report / viva)

### AIS anomaly detection (`analyze_ais` in app.py)
For each ship (`mmsi`), we walk through its pings in time order and flag:
- **AIS_GAP** — if the time between two consecutive pings exceeds a
  threshold (default 60 min), the transponder was likely switched off.
  Real-world illegal dumping is frequently timed with an AIS gap so the ship
  can't be traced to the location.
- **LOITERING** — if a ship's speed stays below ~1 knot for a sustained
  period (default 90 min), it's drifting/idling rather than transiting —
  worth a second look near sensitive waters.

Each vessel gets a simple `risk_score = min(100, flags × 35)`.

### Satellite image detection (`detect_spills_in_image` in app.py)
1. Convert to grayscale, apply a median blur (SAR images are naturally noisy
   — this is called "speckle noise" — so we denoise first).
2. **Otsu's thresholding** automatically finds the best brightness cutoff to
   separate dark regions (candidate oil) from the brighter, rougher sea.
3. **Morphological opening/closing** removes tiny noise specks and fills
   small holes in a detected blob.
4. **Contour detection** finds the boundary of each dark blob; we filter out
   anything smaller than ~0.08% of the image (noise) and compute each blob's
   **elongation ratio** (long/short axis) — real oil slicks are streaky and
   elongated, not perfectly round.
5. **Land-masking heuristic** — blobs that touch the image border and span
   most of that edge are treated as coastline, not open-water slicks, and
   are discarded. (Real pipelines use an actual coastline/land mask layer;
   this is a simplified stand-in.)
6. A confidence score is computed from elongation + relative size, and the
   detection is drawn onto the output image.

### Correlation (`correlate` endpoint)
Uses the **haversine formula** to compute great-circle distance between each
detected slick's estimated lat/lon and each vessel's last known position,
and lists vessels within a configurable radius (default 25 km), sorted by
AIS risk score first.

## 6. Honest limitations (mention these — it shows understanding, not weakness)

- The satellite image detector is a **classical CV pipeline**, not a trained
  model. It works well on the bundled synthetic example and on images with
  a clear dark/light contrast, but would need a labeled SAR dataset
  (e.g. Sentinel-1 + the "Oil Spill Detection Dataset" on Kaggle) and a CNN
  (e.g. U-Net segmentation) for production-grade accuracy — look-alikes like
  algal blooms, calm-wind patches, and grease ice also appear dark in SAR
  and can cause false positives.
- Pixel-to-lat/lon mapping assumes you know the image's geographic bounding
  box (its four-corner coordinates). Real satellite products embed this in
  their metadata (GeoTIFF); here it's passed in manually for the demo.
- AIS thresholds (60 min gap, 90 min loitering, 1 knot) are simplified
  defaults — a real system would tune these per vessel type and sea area.
- No database — everything is processed in memory per request, fine for a
  demo, not for production scale.

## 7. Possible extensions if you have more time later
- Swap the classical detector for a trained U-Net/CNN on real Sentinel-1 SAR
  data (Kaggle has ready-made oil spill segmentation datasets).
- Add a real land/coastline mask (e.g. Natural Earth shapefile) instead of
  the border heuristic.
- Persist historical detections in a database (SQLite/PostgreSQL) to track
  repeat offenders over time.
- Pull live AIS data from a free feed (e.g. AISHub) instead of a static CSV.
