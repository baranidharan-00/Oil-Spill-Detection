import numpy as np
import cv2

np.random.seed(7)
W, H = 800, 600

# geo bounding box matching the AIS sample area
geo_bbox = {"min_lat": 9.6, "max_lat": 10.3, "min_lon": 77.7, "max_lon": 78.6}

def latlon_to_px(lat, lon):
    px = (lon - geo_bbox["min_lon"]) / (geo_bbox["max_lon"] - geo_bbox["min_lon"]) * W
    py = (geo_bbox["max_lat"] - lat) / (geo_bbox["max_lat"] - geo_bbox["min_lat"]) * H
    return int(px), int(py)

# Base "sea surface" - mid-grey with speckle noise (simulates SAR speckle)
base = np.random.normal(150, 18, (H, W)).astype(np.uint8)
base = cv2.GaussianBlur(base, (3, 3), 0)

img = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)

# Draw an elongated dark "oil slick" blob near the AIS gap / loitering location (~9.76, 78.44)
cx, cy = latlon_to_px(9.76, 78.44)
slick_mask = np.zeros((H, W), dtype=np.uint8)
cv2.ellipse(slick_mask, (cx, cy), (90, 28), 35, 0, 360, 255, -1)
cv2.ellipse(slick_mask, (cx+60, cy+35), (55, 18), 50, 0, 360, 255, -1)  # streak tail
slick_mask = cv2.GaussianBlur(slick_mask, (15, 15), 0)

darkened = base.astype(np.int16) - (slick_mask.astype(np.int16) * 0.55)
darkened = np.clip(darkened, 0, 255).astype(np.uint8)
img = cv2.cvtColor(darkened, cv2.COLOR_GRAY2BGR)

# Add a small second speck (noise) to test filtering - too small to count as spill
cv2.circle(img, (150, 100), 4, (60, 60, 60), -1)

# Add a coastline-like darker region in one corner (land, should be filtered by shape/position in a fuller system)
cv2.rectangle(img, (0, 0), (60, 600), (40, 90, 40), -1)

cv2.imwrite("sample_sar_image.png", img)
print("saved image", img.shape, "spill center px", (cx, cy))
