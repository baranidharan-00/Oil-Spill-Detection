"""
Oil Spill Detection Backend
============================
A first-year CSE project demonstrating oil spill detection at sea using:
1. AIS (Automatic Identification System) data analysis -> finds suspicious
   vessel behaviour (AIS gaps / "going dark", loitering, sudden stops).
2. Satellite / SAR image analysis -> finds dark, elongated patches on the
   sea surface using classical image processing (oil dampens capillary
   waves, so it appears as a dark smooth patch in SAR/optical imagery).
3. Correlation -> matches a detected spill's location with nearby vessels
   around the same time, to shortlist possible source ships.

This intentionally uses explainable, classical techniques (thresholding,
contour detection, distance math) instead of a black-box deep learning
model, so it's realistic to build, run and explain in one night.
"""

import io
import math
import os
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, send_file

app = Flask(__name__)

try:
    # Preferred: proper CORS handling via flask-cors (see requirements.txt)
    from flask_cors import CORS
    CORS(app)
except ImportError:
    # Fallback so the API still works for local demos even if flask-cors
    # hasn't been installed yet -- manually add the CORS headers instead.
    @app.after_request
    def add_cors_headers(response):
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        return response

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(BASE_DIR, "sample_data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance between two lat/lon points, in kilometres."""
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def parse_ais_dataframe(df):
    """Normalise expected AIS columns and parse timestamps."""
    df.columns = [c.strip().lower() for c in df.columns]
    required = {"mmsi", "timestamp", "lat", "lon", "speed"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"AIS data missing required columns: {missing}")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["mmsi", "timestamp"])
    return df


# ---------------------------------------------------------------------------
# 1. AIS ANOMALY DETECTION
# ---------------------------------------------------------------------------

def analyze_ais(df, gap_minutes_threshold=60, loiter_speed_knots=1.0,
                 loiter_duration_minutes=90):
    """
    For each vessel (mmsi), look through its consecutive AIS pings and flag:
      - AIS GAP: a big time jump between two pings (transponder switched off
        -> classic sign of illegal discharge / avoiding detection).
      - LOITERING: sustained very low speed in one area (could be a ship
        pumping out ballast/waste, or a tanker idling suspiciously).
    Returns per-vessel summary + full track for plotting.
    """
    results = []
    tracks = {}

    for mmsi, g in df.groupby("mmsi"):
        g = g.reset_index(drop=True)
        tracks[str(mmsi)] = g[["timestamp", "lat", "lon", "speed"]].assign(
            timestamp=lambda x: x["timestamp"].astype(str)
        ).to_dict(orient="records")

        flags = []
        loiter_start = None

        for i in range(1, len(g)):
            prev, cur = g.iloc[i - 1], g.iloc[i]
            gap_min = (cur["timestamp"] - prev["timestamp"]).total_seconds() / 60.0

            # --- AIS gap check ---
            if gap_min >= gap_minutes_threshold:
                dist_km = haversine_km(prev["lat"], prev["lon"], cur["lat"], cur["lon"])
                flags.append({
                    "type": "AIS_GAP",
                    "severity": "high",
                    "from_time": str(prev["timestamp"]),
                    "to_time": str(cur["timestamp"]),
                    "gap_minutes": round(gap_min, 1),
                    "distance_km_covered": round(dist_km, 2),
                    "lat": cur["lat"], "lon": cur["lon"],
                    "message": f"Transponder silent for {round(gap_min)} min "
                               f"(possible deliberate AIS shutdown)."
                })

            # --- Loitering check (very low speed sustained) ---
            if cur["speed"] <= loiter_speed_knots:
                if loiter_start is None:
                    loiter_start = prev["timestamp"]
            else:
                if loiter_start is not None:
                    dur_min = (prev["timestamp"] - loiter_start).total_seconds() / 60.0
                    if dur_min >= loiter_duration_minutes:
                        flags.append({
                            "type": "LOITERING",
                            "severity": "medium",
                            "from_time": str(loiter_start),
                            "to_time": str(prev["timestamp"]),
                            "duration_minutes": round(dur_min, 1),
                            "lat": prev["lat"], "lon": prev["lon"],
                            "message": f"Vessel drifted/idled for {round(dur_min)} min "
                                       f"at low speed."
                        })
                loiter_start = None

        last = g.iloc[-1]
        results.append({
            "mmsi": str(mmsi),
            "num_points": len(g),
            "last_position": {"lat": last["lat"], "lon": last["lon"],
                               "timestamp": str(last["timestamp"])},
            "flags": flags,
            "risk_score": min(100, len(flags) * 35),
        })

    results.sort(key=lambda r: r["risk_score"], reverse=True)
    return results, tracks


# ---------------------------------------------------------------------------
# 2. SATELLITE / SAR IMAGE SPILL DETECTION
# ---------------------------------------------------------------------------

def detect_spills_in_image(image_bytes):
    """
    Classical oil-spill detection pipeline for a SAR/satellite grayscale
    image:
      1. Grayscale + denoise (median blur) -> SAR images are noisy (speckle).
      2. Otsu adaptive thresholding -> separates dark (oil-dampened, low
         backscatter) regions from the brighter rough sea surface.
      3. Contour extraction + shape filtering -> real oil slicks tend to be
         elongated, irregular, and above a minimum area; this filters out
         small noise specks and land/artifacts.
      4. Draw + return annotated image and spill metadata (area, bbox,
         estimated centre lat/lon if a geo-bounding-box is supplied).
    """
    file_bytes = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image. Please upload a valid PNG/JPG.")

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.medianBlur(gray, 5)

    # Otsu's method automatically finds the best threshold to split
    # dark (potential oil) vs bright (open water) pixels
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Clean up small speckle noise
    kernel = np.ones((5, 5), np.uint8)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area = 0.0008 * (h * w)  # ignore specks smaller than ~0.08% of image
    detections = []
    annotated = img.copy()

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        x, y, cw, ch = cv2.boundingRect(cnt)

        # Simple land-masking heuristic: real oil-spill pipelines mask out
        # land before detection. Here we approximate that by discarding
        # blobs that touch the image border and span a large fraction of
        # that edge (typical signature of coastline, not an open-water
        # slick, which is usually a compact blob away from the border).
        touches_left = x <= 1
        touches_top = y <= 1
        touches_right = (x + cw) >= (w - 1)
        touches_bottom = (y + ch) >= (h - 1)
        spans_full_height = ch >= 0.85 * h
        spans_full_width = cw >= 0.85 * w
        if (touches_left or touches_right) and spans_full_height:
            continue
        if (touches_top or touches_bottom) and spans_full_width:
            continue

        rect = cv2.minAreaRect(cnt)
        (rw, rh) = rect[1]
        elongation = max(rw, rh) / (min(rw, rh) + 1e-5)

        # Oil slicks are usually elongated/irregular, not perfect small circles
        confidence = min(0.98, 0.45 + 0.08 * min(elongation, 6) + 0.05 * min(area / min_area, 5))

        cx, cy = x + cw / 2, y + ch / 2
        detections.append({
            "bbox": {"x": int(x), "y": int(y), "w": int(cw), "h": int(ch)},
            "center_px": {"x": round(cx, 1), "y": round(cy, 1)},
            "area_px": round(float(area), 1),
            "area_percent_of_image": round(100 * area / (h * w), 3),
            "elongation": round(float(elongation), 2),
            "confidence": round(float(confidence), 2),
        })

        box = cv2.boxPoints(rect).astype(int)
        cv2.drawContours(annotated, [box], 0, (0, 0, 255), 2)
        cv2.putText(annotated, f"spill {confidence:.0%}", (x, max(0, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    detections.sort(key=lambda d: d["area_px"], reverse=True)

    ok, buf = cv2.imencode(".png", annotated)
    annotated_bytes = buf.tobytes()

    return detections, annotated_bytes, {"width": w, "height": h}


def pixel_to_latlon(px, py, img_w, img_h, geo_bbox):
    """
    Map a pixel coordinate to lat/lon using a linear geo-bounding-box.
    geo_bbox = {min_lat, max_lat, min_lon, max_lon} representing what
    the four corners of the image correspond to on the map.
    """
    lon = geo_bbox["min_lon"] + (px / img_w) * (geo_bbox["max_lon"] - geo_bbox["min_lon"])
    lat = geo_bbox["max_lat"] - (py / img_h) * (geo_bbox["max_lat"] - geo_bbox["min_lat"])
    return lat, lon


# ---------------------------------------------------------------------------
# ROUTES
# ---------------------------------------------------------------------------

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "time": datetime.utcnow().isoformat()})


@app.route("/api/ais/sample", methods=["GET"])
def ais_sample():
    """Return the bundled sample AIS CSV as JSON rows, for a quick demo."""
    df = pd.read_csv(os.path.join(SAMPLE_DIR, "ais_sample.csv"))
    return jsonify(df.to_dict(orient="records"))


@app.route("/api/ais/analyze", methods=["POST"])
def ais_analyze():
    """
    Accepts either:
      - multipart/form-data with a 'file' CSV upload, or
      - no file at all -> falls back to bundled sample data
    Returns anomaly analysis + tracks for the map.
    """
    try:
        if "file" in request.files and request.files["file"].filename:
            df = pd.read_csv(request.files["file"])
        else:
            df = pd.read_csv(os.path.join(SAMPLE_DIR, "ais_sample.csv"))

        df = parse_ais_dataframe(df)
        results, tracks = analyze_ais(df)
        return jsonify({"vessels": results, "tracks": tracks})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/satellite/sample", methods=["GET"])
def satellite_sample():
    return send_file(os.path.join(SAMPLE_DIR, "sample_sar_image.png"), mimetype="image/png")


@app.route("/api/satellite/detect", methods=["POST"])
def satellite_detect():
    """
    Accepts either an uploaded image file, or falls back to the bundled
    sample SAR-style image. Returns detected spill regions + saves an
    annotated image that the frontend can display.
    """
    try:
        if "file" in request.files and request.files["file"].filename:
            image_bytes = request.files["file"].read()
        else:
            with open(os.path.join(SAMPLE_DIR, "sample_sar_image.png"), "rb") as f:
                image_bytes = f.read()

        detections, annotated_bytes, dims = detect_spills_in_image(image_bytes)

        out_path = os.path.join(OUTPUT_DIR, "annotated.png")
        with open(out_path, "wb") as f:
            f.write(annotated_bytes)

        # Optional geo bounding box passed by the frontend (query params)
        geo_bbox = None
        keys = ["min_lat", "max_lat", "min_lon", "max_lon"]
        if all(k in request.form for k in keys):
            geo_bbox = {k: float(request.form[k]) for k in keys}
            for d in detections:
                lat, lon = pixel_to_latlon(d["center_px"]["x"], d["center_px"]["y"],
                                            dims["width"], dims["height"], geo_bbox)
                d["lat"] = round(lat, 5)
                d["lon"] = round(lon, 5)

        return jsonify({
            "detections": detections,
            "image_dims": dims,
            "annotated_image_url": "/api/satellite/annotated",
            "geo_bbox": geo_bbox,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/satellite/annotated", methods=["GET"])
def satellite_annotated():
    path = os.path.join(OUTPUT_DIR, "annotated.png")
    if not os.path.exists(path):
        return jsonify({"error": "No annotated image yet. Run detection first."}), 404
    return send_file(path, mimetype="image/png")


@app.route("/api/correlate", methods=["POST"])
def correlate():
    """
    Given spill detections (with lat/lon) and AIS vessel last-known
    positions, find vessels within `radius_km` of each spill -> these are
    the "suspect" ships that may be the source.
    """
    try:
        payload = request.get_json(force=True)
        spills = payload.get("spills", [])
        vessels = payload.get("vessels", [])
        radius_km = float(payload.get("radius_km", 25))

        report = []
        for spill in spills:
            if "lat" not in spill or "lon" not in spill:
                continue
            suspects = []
            for v in vessels:
                pos = v.get("last_position")
                if not pos:
                    continue
                dist = haversine_km(spill["lat"], spill["lon"], pos["lat"], pos["lon"])
                if dist <= radius_km:
                    suspects.append({
                        "mmsi": v["mmsi"],
                        "distance_km": round(dist, 2),
                        "risk_score": v.get("risk_score", 0),
                    })
            suspects.sort(key=lambda s: (-s["risk_score"], s["distance_km"]))
            report.append({"spill": spill, "suspect_vessels": suspects})

        return jsonify({"correlation_report": report})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True, port=5000)
