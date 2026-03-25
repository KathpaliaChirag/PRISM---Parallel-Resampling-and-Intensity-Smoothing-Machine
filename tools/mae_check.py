#!/usr/bin/env python3
# tools/mae_check.py
# checks MAE between approx_knn.txt and knn.txt
# usage: python3 tools/mae_check.py

import sys

def read_intensities(filename):
    vals = []
    with open(filename) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 4:
                vals.append(int(parts[3]))
    return vals

try:
    exact  = read_intensities('knn.txt')
    approx = read_intensities('approx_knn.txt')
except FileNotFoundError as e:
    print(f"missing file: {e}")
    sys.exit(1)

if len(exact) != len(approx):
    print(f"length mismatch: exact={len(exact)} approx={len(approx)}")
    sys.exit(1)

mae = sum(abs(a - b) for a, b in zip(exact, approx)) / len(exact)
threshold = 3.0

print(f"MAE: {mae:.4f}  (threshold: {threshold})")
if mae <= threshold:
    print("PASS - within threshold")
else:
    print("FAIL - exceeds threshold")