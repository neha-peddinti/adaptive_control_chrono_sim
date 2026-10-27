#!/usr/bin/env python3
"""
Generate a two-zone stiffness CSV for the straight line experiment.
- x >= 3.0: high stiffness (4 N/cm^3 = 4e6 N/m^3)
- x <  3.0: low stiffness  (2 N/cm^3 = 2e6 N/m^3)

Terrain bounds: -10 to 10 in both x and y.
Resolution: 0.1m (coarser than sim mesh for fast plotting)

Output: scripts/stiffness_straight_line.csv
"""

import numpy as np
import os

RESOLUTION    = 0.1       # m
X_MIN, X_MAX  = -10, 10
Y_MIN, Y_MAX  = -10, 10
CHANGE_LINE_X = 3.0
STIFFNESS_HIGH = 4e6
STIFFNESS_LOW  = 2e6

output_path = os.path.join(
    os.path.expanduser("~"),
    "ros2_ws/src/chrono_sim/scripts/stiffness_straight_line.csv"
)

xs = np.arange(X_MIN, X_MAX + RESOLUTION, RESOLUTION)
ys = np.arange(Y_MIN, Y_MAX + RESOLUTION, RESOLUTION)

rows = []
for y in ys:
    for x in xs:
        stiffness = STIFFNESS_HIGH if x >= CHANGE_LINE_X else STIFFNESS_LOW
        rows.append(f"{x:.3f},{y:.3f},{stiffness:.1f}")

with open(output_path, 'w') as f:
    f.write("x,y,stiffness\n")
    f.write("\n".join(rows))

print(f"Written {len(rows)} points to {output_path}")