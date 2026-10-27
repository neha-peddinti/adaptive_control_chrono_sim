import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# --- Load CSV file ---
test_name = "simple_success"
file_path = Path.home() / "ros2_ws" / "src" / "chrono_sim" / "scripts" / f"{test_name}_output_data.csv"
df = pd.read_csv(file_path)

# --- Extract values ---
time = df["time_s"].values
vx = df["vel_x"].astype(float).values
vy = df["vel_y"].astype(float).values
px = df["pos_x"].astype(float).values
py = df["pos_y"].astype(float).values

# Waypoint direction vectors
dx = (df["next_wp_x"] - df["prev_wp_x"]).astype(float).values
dy = (df["next_wp_y"] - df["prev_wp_y"]).astype(float).values
norm = np.sqrt(dx**2 + dy**2)

# Normalize direction vectors (force float arrays)
dx_unit = np.divide(dx, norm, out=np.zeros(norm.shape, dtype=float), where=norm != 0)
dy_unit = np.divide(dy, norm, out=np.zeros(norm.shape, dtype=float), where=norm != 0)

# --- Compute projections ---
# Velocity projected along waypoint direction
productive_velocity = vx * dx_unit + vy * dy_unit

# Position projected along waypoint direction
rel_x = px - df["prev_wp_x"].astype(float).values
rel_y = py - df["prev_wp_y"].astype(float).values
productive_position = rel_x * dx_unit + rel_y * dy_unit

# --- Plot: Productive Velocity ---
plt.figure(figsize=(12, 5))
unique_segments = list(zip(df["prev_wp_x"], df["prev_wp_y"], df["next_wp_x"], df["next_wp_y"]))
segment_ids = [unique_segments.index(seg) for seg in unique_segments]

cmap = plt.cm.get_cmap("tab10", len(set(segment_ids)))
for seg_id in sorted(set(segment_ids)):
    mask = np.array(segment_ids) == seg_id
    plt.plot(time[mask], productive_velocity[mask], color=cmap(seg_id), label=f"Segment {seg_id+1}")

plt.xlabel("Time (s)")
plt.ylabel("Velocity along waypoint direction (m/s)")
plt.title("Productive Velocity Over Time (Segmented)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# --- Plot: Productive Position ---
plt.figure(figsize=(12, 5))
for seg_id in sorted(set(segment_ids)):
    mask = np.array(segment_ids) == seg_id
    plt.plot(time[mask], productive_position[mask], color=cmap(seg_id), label=f"Segment {seg_id+1}")

plt.xlabel("Time (s)")
plt.ylabel("Position along waypoint direction (m)")
plt.title("Productive Position Over Time (Segmented)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
