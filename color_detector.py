"""
File: color_detector.py
Project: Rubik's Cube Face Detection
Course: ECE 4554
Author: Artur Primo
Date: December 6, 2026
Description: Classify the sticker colors in a normalized cube face.
"""

import argparse
from pathlib import Path
import cv2
import numpy as np
import json

#https://www.schemecolor.com/rubik-cube-colors.php
#https://www.w3.org/TR/css-color-4/#named-colors 
#values are [blue, green, red].
REFERENCE_BGR = {
    "red":    [0, 0, 185],      #B90000
    "orange": [0, 89, 255],     #FF5900
    "yellow": [0, 213, 255],    #FFD500
    "green":  [72, 155, 0],     #009B48
    "blue": [255, 191, 0],     #00BFFF
    "white":  [255, 255, 255],  #FFFFFF
}


def sample_stickers(face):
    height, width = face.shape[:2]
    x_edges = np.linspace(0, width, 4, dtype=int)
    y_edges = np.linspace(0, height, 4, dtype=int)
    samples = []

    #read nine cells left to right and top to bottom.
    for row in range(3):
        for column in range(3):
            left, right = x_edges[column:column + 2]
            top, bottom = y_edges[row:row + 2]

            #keep middle 30% of each cell to avoid any borders.
            x_margin = int(0.35 * (right - left))
            y_margin = int(0.35 * (bottom - top))
            patch = face[top + y_margin:bottom - y_margin,
                         left + x_margin:right - x_margin]

            #median of each BGR channel across the patch.
            samples.append(np.median(patch, axis=(0, 1)))

    return np.array(samples)


def bgr_to_lab(colors):
    #expecting of float BGR values between 0 and 1
    bgr = np.asarray(colors, dtype=np.float32).reshape(-1, 1, 3) / 255.0
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3)


def detect_colors(face):
    samples = sample_stickers(face)
    color_names = list(REFERENCE_BGR)

    #convert both samples and references to lab before comparing
    references_lab = bgr_to_lab(list(REFERENCE_BGR.values()))
    labels = []

    for sticker_lab in bgr_to_lab(samples):
        #pick the reference with the smallest color distance
        distances = np.linalg.norm(references_lab - sticker_lab, axis=1)
        closest = int(np.argmin(distances))
        labels.append(color_names[closest])

    return np.array(labels).reshape(3, 3)


def main():
    parser = argparse.ArgumentParser(
        description="Read nine colors from a normalized cube face."
    )
    parser.add_argument("image", type=Path)
    args = parser.parse_args()

    face = cv2.imread(str(args.image))
    if face is None:
        parser.exit(1, f"Could not read {args.image}\n")
    if min(face.shape[:2]) < 3 or face.shape[0] != face.shape[1]:
        parser.exit(1, "Use a square face image from face_normalization.py.\n")

    # Convert the 3×3 NumPy array to a nested list for JSON.
    color_grid = detect_colors(face).tolist()

    # Save the matrix next to the normalized image.
    output_path = args.image.with_name(f"{args.image.stem}_colors.json")
    output_path.write_text(json.dumps(color_grid), encoding="utf-8")

    print("[")
    print(",\n".join(f"  {json.dumps(row)}" for row in color_grid))
    print("]")
    print(f"Saved {output_path}")
    

if __name__ == "__main__":
    main()