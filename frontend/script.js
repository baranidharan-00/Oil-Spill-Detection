// ============================================================
// SLICKWATCH frontend logic
// Talks to the Flask backend at BACKEND_URL for:
//   - AIS anomaly analysis
//   - Satellite image spill detection
//   - Spill <-> vessel correlation
// ============================================================

const BACKEND_URL = "http://localhost:5000";
document.getElementById("backendUrlLabel").textContent = BACKEND_URL;

// ---- state ----
let lastVessels = [];
let lastSpills = [];
let vesselMarkers = [];
let spillMarkers = [];
let trackLines = [];

// ---- map setup ----
const map = L.map("map", { zoomControl: true }).setView([9.9, 78.1], 9);
L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
  attribution: "&copy; OpenStreetMap contributors",
  maxZoom: 15,
}).addTo(map);

// ---- clock ----
function tickClock() {
  document.getElementById("clock").textContent = new Date().toUTCString().slice(17, 25) + " UTC";
}
setInterval(tickClock, 1000);
tickClock();

// ---- API health check ----
async function checkHealth() {
  const chip = document.getElementById("apiStatus");
  try {
    const res = await fetch(`${BACKEND_URL}/api/health`);
    if (!res.ok) throw new Error();
    chip.textContent = "backend online";
    chip.className = "status-chip ok";
  } catch (e) {
    chip.textContent = "backend offline — start app.py";
    chip.className = "status-chip err";
  }
}
checkHealth();
setInterval(checkHealth, 8000);

// ---- file name display ----
document.getElementById("aisFile").addEventListener("change", (e) => {
  document.getElementById("aisFileName").textContent = e.target.files[0]
    ? e.target.files[0].name
    : "No file — sample data ready";
});
document.getElementById("satFile").addEventListener("change", (e) => {
  document.getElementById("satFileName").textContent = e.target.files[0]
    ? e.target.files[0].name
    : "No file — sample frame ready";
});

// ============================================================
// AIS ANALYSIS
// ============================================================
document.getElementById("runAis").addEventListener("click", async () => {
  const btn = document.getElementById("runAis");
  btn.textContent = "Analyzing…";
  btn.disabled = true;
  try {
    const fileInput = document.getElementById("aisFile");
    const form = new FormData();
    if (fileInput.files[0]) form.append("file", fileInput.files[0]);

    const res = await fetch(`${BACKEND_URL}/api/ais/analyze`, { method: "POST", body: form });
    const data = await res.json();
    if (data.error) throw new Error(data.error);

    lastVessels = data.vessels;
    renderVesselList(data.vessels);
    renderTracks(data.tracks, data.vessels);
    maybeEnableCorrelate();
  } catch (e) {
    alert("AIS analysis failed: " + e.message);
  } finally {
    btn.textContent = "Analyze vessel behaviour";
    btn.disabled = false;
  }
});

function riskClass(score) {
  if (score >= 70) return "risk-high";
  if (score >= 35) return "risk-med";
  return "risk-low";
}

function renderVesselList(vessels) {
  const el = document.getElementById("vesselList");
  if (!vessels.length) {
    el.innerHTML = `<div class="empty-state">No vessels found in data.</div>`;
    return;
  }
  el.innerHTML = vessels.map(v => `
    <div class="card">
      <div class="card-top">
        <span class="card-title">MMSI ${v.mmsi}</span>
        <span class="risk-pill ${riskClass(v.risk_score)}">risk ${v.risk_score}</span>
      </div>
      <div class="card-sub">${v.num_points} pings · last @ ${v.last_position.lat.toFixed(3)}, ${v.last_position.lon.toFixed(3)}</div>
      ${v.flags.length ? `<div class="card-flags">
        ${v.flags.map(f => `
          <div class="flag-row ${f.severity}">
            <span class="flag-type">${f.type}</span>${f.message}
          </div>`).join("")}
      </div>` : `<div class="card-sub" style="margin-top:6px;">No anomalies detected</div>`}
    </div>
  `).join("");
}

function renderTracks(tracks, vessels) {
  vesselMarkers.forEach(m => map.removeLayer(m));
  trackLines.forEach(l => map.removeLayer(l));
  vesselMarkers = [];
  trackLines = [];

  const riskByMmsi = {};
  vessels.forEach(v => riskByMmsi[v.mmsi] = v.risk_score);

  const bounds = [];
  Object.entries(tracks).forEach(([mmsi, points]) => {
    if (!points.length) return;
    const latlngs = points.map(p => [p.lat, p.lon]);
    latlngs.forEach(ll => bounds.push(ll));

    const risk = riskByMmsi[mmsi] || 0;
    const color = risk >= 70 ? "#E1554B" : risk >= 35 ? "#D98B3E" : "#5FA8D3";

    const line = L.polyline(latlngs, { color, weight: 2, opacity: 0.7 }).addTo(map);
    trackLines.push(line);

    const last = points[points.length - 1];
    const marker = L.circleMarker([last.lat, last.lon], {
      radius: 7, color: "#fff", weight: 1.5, fillColor: color, fillOpacity: 0.9,
    }).addTo(map).bindPopup(`<b>MMSI ${mmsi}</b><br>Risk score: ${risk}<br>Speed: ${last.speed} kn`);
    vesselMarkers.push(marker);
  });

  if (bounds.length) map.fitBounds(bounds, { padding: [30, 30] });
}

// ============================================================
// SATELLITE DETECTION
// ============================================================
document.getElementById("runSat").addEventListener("click", async () => {
  const btn = document.getElementById("runSat");
  btn.textContent = "Scanning…";
  btn.disabled = true;
  try {
    const fileInput = document.getElementById("satFile");
    const form = new FormData();
    if (fileInput.files[0]) form.append("file", fileInput.files[0]);
    // Geo bounding box matching the sample AIS area, so detections can be
    // mapped back to lat/lon. In a real system this would come from the
    // satellite pass metadata.
    form.append("min_lat", "9.6");
    form.append("max_lat", "10.3");
    form.append("min_lon", "77.7");
    form.append("max_lon", "78.6");

    const res = await fetch(`${BACKEND_URL}/api/satellite/detect`, { method: "POST", body: form });
    const data = await res.json();
    if (data.error) throw new Error(data.error);

    lastSpills = data.detections;
    document.getElementById("detCount").textContent = `${data.detections.length} region${data.detections.length === 1 ? "" : "s"}`;

    const img = document.getElementById("satImage");
    img.src = `${BACKEND_URL}${data.annotated_image_url}?t=${Date.now()}`;
    img.style.display = "block";
    document.getElementById("imagePlaceholder").style.display = "none";

    renderSpillList(data.detections);
    renderSpillMarkers(data.detections);
    maybeEnableCorrelate();
  } catch (e) {
    alert("Satellite detection failed: " + e.message);
  } finally {
    btn.textContent = "Scan for slicks";
    btn.disabled = false;
  }
});

function renderSpillList(detections) {
  const el = document.getElementById("spillList");
  if (!detections.length) {
    el.innerHTML = `<div class="empty-state">No dark, oil-like regions detected in this frame.</div>`;
    return;
  }
  el.innerHTML = detections.map((d, i) => `
    <div class="card">
      <div class="card-top">
        <span class="card-title">Region ${i + 1}</span>
        <span class="risk-pill ${d.confidence >= 0.75 ? "risk-high" : "risk-med"}">conf ${Math.round(d.confidence * 100)}%</span>
      </div>
      <div class="card-sub">
        area ${d.area_percent_of_image}% of frame · elongation ${d.elongation}x
        ${d.lat !== undefined ? `<br>@ ${d.lat}, ${d.lon}` : ""}
      </div>
    </div>
  `).join("");
}

function renderSpillMarkers(detections) {
  spillMarkers.forEach(m => map.removeLayer(m));
  spillMarkers = [];
  detections.forEach((d, i) => {
    if (d.lat === undefined) return;
    const marker = L.circleMarker([d.lat, d.lon], {
      radius: 10 + Math.min(10, d.area_percent_of_image * 3),
      color: "#fff", weight: 1.5, fillColor: "#D98B3E", fillOpacity: 0.55,
    }).addTo(map).bindPopup(`<b>Detected slick ${i + 1}</b><br>Confidence: ${Math.round(d.confidence * 100)}%<br>Area: ${d.area_percent_of_image}% of frame`);
    spillMarkers.push(marker);
  });
}

// ============================================================
// CORRELATION
// ============================================================
function maybeEnableCorrelate() {
  document.getElementById("runCorrelate").disabled = !(lastVessels.length && lastSpills.some(d => d.lat !== undefined));
}

document.getElementById("runCorrelate").addEventListener("click", async () => {
  const btn = document.getElementById("runCorrelate");
  btn.textContent = "Correlating…";
  btn.disabled = true;
  try {
    const res = await fetch(`${BACKEND_URL}/api/correlate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ spills: lastSpills.filter(d => d.lat !== undefined), vessels: lastVessels, radius_km: 25 }),
    });
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    renderCorrelation(data.correlation_report);
  } catch (e) {
    alert("Correlation failed: " + e.message);
  } finally {
    btn.textContent = "Correlate spill ↔ vessels";
    btn.disabled = false;
  }
});

function renderCorrelation(report) {
  const el = document.getElementById("correlationList");
  if (!report.length) {
    el.innerHTML = `<div class="empty-state">No geolocated spills to correlate yet.</div>`;
    return;
  }
  el.innerHTML = report.map((r, i) => `
    <div class="card">
      <div class="card-top">
        <span class="card-title">Slick ${i + 1} @ ${r.spill.lat}, ${r.spill.lon}</span>
      </div>
      ${r.suspect_vessels.length ? r.suspect_vessels.map(s => `
        <div class="suspect-row">
          <span>MMSI ${s.mmsi} (risk ${s.risk_score})</span>
          <span>${s.distance_km} km away</span>
        </div>
      `).join("") : `<div class="card-sub">No vessels found within 25 km — check AIS gap locations.</div>`}
    </div>
  `).join("");
}
