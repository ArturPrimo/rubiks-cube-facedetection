"""
File: face_normalization.py
Project: Rubik's Cube Face Detection
Course: ECE 4554
Author: Artur Primo
Date: December 6, 2026
Description: Perspective-correct a detected face into a square image.
"""

import argparse
from pathlib import Path
import cv2
import numpy as np

from face_outline import detect_outline

def normalize_face(image, corners, size=300):
    #recycle four corners in the order returned by the detector.
    #OpenCV expects four (x, y) points as float32 format
    source = np.asarray(corners, dtype=np.float32)

    #square has pixel coordinates from 0 to size - 1:
    last = size - 1
    destination = np.array(
        [[0, 0], [last, 0], [last, last], [0, last]],
        dtype=np.float32,
    )

    #calculate and applyinh how to map the original corners to the square
    transform = cv2.getPerspectiveTransform(source, destination)
    return cv2.warpPerspective(image, transform, (size, size))



def main():
    parser = argparse.ArgumentParser(description="Straighten one Rubik's Cube face.")
    parser.add_argument("image", type=Path)
    args = parser.parse_args()

    #read the original image
    image = cv2.imread(str(args.image))
    if image is None:
        parser.exit(1, f"Could not read {args.image}\n")

    #detect the four corners and straighten the face.
    corners, edge_map = detect_outline(image)
    if corners is None:
        parser.exit(1, "No face outline found.\n")

    normalized = normalize_face(image, corners)

    #create the results folder and find the highest number file suffix
    output_folder = Path("results")
    output_folder.mkdir(parents=True, exist_ok=True)

    highest_number = 0
    for saved_image in output_folder.glob("normalized*.png"):
        number = saved_image.stem.removeprefix("normalized")
        if number.isdecimal():
            highest_number = max(highest_number, int(number))

    #save image
    output_path = output_folder / f"normalized{highest_number + 1}.png"
    if not cv2.imwrite(str(output_path), normalized):
        parser.exit(1, f"Could not save {output_path}\n")

    print(f"Saved {output_path}")

if __name__ == "__main__":
    main()