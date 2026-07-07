import pandas as pd
from datetime import datetime, timedelta
import random

random.seed(42)
rows = []

# Vessel 1: normal tanker, sailing steadily, no issues
t0 = datetime(2026, 7, 4, 0, 0, 0)
lat, lon = 9.90, 78.10
for i in range(40):
    t = t0 + timedelta(minutes=15*i)
    lat += 0.004 + random.uniform(-0.0005, 0.0005)
    lon += 0.003 + random.uniform(-0.0005, 0.0005)
    speed = round(random.uniform(11, 14), 1)
    rows.append([200000001, t.isoformat(), round(lat,5), round(lon,5), speed, 45])

# Vessel 2: suspicious tanker - goes dark (AIS gap) near a location, reappears later further away
t0 = datetime(2026, 7, 4, 1, 0, 0)
lat, lon = 9.70, 78.40
for i in range(10):
    t = t0 + timedelta(minutes=15*i)
    lat += 0.003
    lon += 0.002
    speed = round(random.uniform(10, 13), 1)
    rows.append([200000002, t.isoformat(), round(lat,5), round(lon,5), speed, 90])
# AIS GAP: transponder off for 2.5 hours here (near 9.73, 78.42) - this is where spill will be
gap_t = t0 + timedelta(minutes=15*10) + timedelta(hours=2, minutes=30)
lat += 0.01
lon += 0.01
rows.append([200000002, gap_t.isoformat(), round(lat,5), round(lon,5), 12.0, 90])
for i in range(1, 8):
    t = gap_t + timedelta(minutes=15*i)
    lat += 0.003
    lon += 0.002
    speed = round(random.uniform(10, 13), 1)
    rows.append([200000002, t.isoformat(), round(lat,5), round(lon,5), speed, 90])

# Vessel 3: loitering vessel - slows down and drifts for ~2 hours near same spill area
t0 = datetime(2026, 7, 4, 2, 0, 0)
lat, lon = 9.75, 78.44
for i in range(6):
    t = t0 + timedelta(minutes=15*i)
    lat += 0.002
    lon += 0.001
    rows.append([200000003, t.isoformat(), round(lat,5), round(lon,5), round(random.uniform(9,11),1), 200])
# loitering phase: very low speed for 2 hours
for i in range(8):
    t = t0 + timedelta(minutes=15*(6+i))
    lat += 0.0002
    lon += 0.0001
    rows.append([200000003, t.isoformat(), round(lat,5), round(lon,5), round(random.uniform(0.1,0.8),1), 200])
for i in range(6):
    t = t0 + timedelta(minutes=15*(14+i))
    lat += 0.003
    lon += 0.002
    rows.append([200000003, t.isoformat(), round(lat,5), round(lon,5), round(random.uniform(9,12),1), 200])

# Vessel 4: another normal cargo ship far away, no issues
t0 = datetime(2026, 7, 4, 0, 30, 0)
lat, lon = 10.20, 77.80
for i in range(30):
    t = t0 + timedelta(minutes=20*i)
    lat -= 0.003
    lon += 0.004
    speed = round(random.uniform(13, 16), 1)
    rows.append([200000004, t.isoformat(), round(lat,5), round(lon,5), speed, 270])

df = pd.DataFrame(rows, columns=["mmsi", "timestamp", "lat", "lon", "speed", "course"])
df = df.sort_values(["mmsi", "timestamp"])
df.to_csv("ais_sample.csv", index=False)
print(df.groupby("mmsi").size())
print("saved", len(df), "rows")
