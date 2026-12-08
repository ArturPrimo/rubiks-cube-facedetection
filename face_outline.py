"""
File: face_outline.py
Project: Rubik's Cube Face Detection
Course: ECE 4554
Author: Artur Primo
Modified by: Marina Yamamoto Borges in December 7, 2026
Date: December 6, 2026
Description: Detect and outline a Rubik's Cube face in an image.
"""

import argparse
from pathlib import Path
import cv2
import numpy as np


def find_cube_silhouette(gray):
    frame_edges = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    background = float(np.median(frame_edges))
    center = gray[
        gray.shape[0] // 3:2 * gray.shape[0] // 3,
        gray.shape[1] // 3:2 * gray.shape[1] // 3,
    ]
    dark_foreground = float(np.median(center)) < background

    kernel_size = max(3, 2 * round(0.006 * min(gray.shape)) + 1) #making kernel scale with image
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)

    largest = None
    for margin in range(40, 151, 10):
        threshold = int(background - margin if dark_foreground else background + margin)
        threshold = max(0, min(255, threshold))
        if dark_foreground:
            mask = cv2.inRange(gray, 0, threshold)
        else:
            mask = cv2.inRange(gray, threshold, 255)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        candidates = []
        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)
            if (
                x == 0 or y == 0
                or x + width >= gray.shape[1]
                or y + height >= gray.shape[0]
            ):
                continue
            hull_candidate = cv2.convexHull(contour)
            area_ratio = cv2.contourArea(hull_candidate) / gray.size
            if 0.035 <= area_ratio <= 0.85:
                candidates.append((contour, hull_candidate))

        if candidates:
            largest = max(candidates, key=lambda item: cv2.contourArea(item[0]))[1]
            break

    if largest is None:
        return None

    perimeter = cv2.arcLength(largest, True)
    polygon = None
    for epsilon in (0.01, 0.018, 0.04):
        candidate = cv2.approxPolyDP(largest, epsilon * perimeter, True)
        if len(candidate) in (4, 6):
            polygon = candidate
            break
    if polygon is None:
        return None
    return polygon.reshape(-1, 2) #making each row (x, y)


def find_seam_junction(silhouette, edges):
    #Handling when the cube has a 6 corner silhouette. Trying to look for a point
    #where 3 faces meet. Useful for when cubes are at an angle

    x, y, width, height = cv2.boundingRect(silhouette)
    cube_size = min(width, height)

    mask = np.zeros_like(edges) #black_image same size as edge map
    cv2.fillConvexPoly(mask, silhouette, 255) #paints white inside of the new image
    inside_distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    edge_distance = cv2.distanceTransform(cv2.bitwise_not(edges), cv2.DIST_L2, 5)

    
    step = max(2, round(0.006 * cube_size)) #setting space between testing points.
    rows, cols = np.mgrid[y:y + height:step, x:x + width:step] #create grid of row, col coord
    points = np.column_stack((cols.ravel(), rows.ravel())) #flattening

    #true when a point is farther than 0.16 cube size from border:
    interior = inside_distance[points[:, 1], points[:, 0]] > 0.16 * cube_size
    points = points[interior]

    #if there are no interior points to try with, give up.
    if len(points) == 0:
        return None, None

    #init of best candidate variables
    best_score = 0.0
    best_junction = None
    best_offset = None

    #checking for proposed seam while avoiding endpoints, hence 8% to 94%
    fractions = np.linspace(0.08, 0.94, 48).reshape(1, 1, -1, 1)
    #controlling how quickly a sample score drops as it gets farther from a Canny edge.
    tolerance = max(2.0, 0.013 * cube_size)

    for offset in (0, 1):

        anchors = silhouette[offset::2]

        #samplin along three proposed ridges, measure distance to Canny edges
        rays = points[:, None, :] - anchors[None, :, :]
        samples = anchors[None, :, None, :] + rays[:, :, None, :] * fractions
        pixels = np.rint(samples).astype(np.int32)
        distances = edge_distance[pixels[..., 1], pixels[..., 0]]
        
        #np.exp gives sample score of 1 if lands on an edge, reaches 0 if farther from edge
        support = np.exp(-np.square(distances / tolerance)).mean(axis=2)
        weakest = support.min(axis=1)
        
        scores = 0.55 * support.mean(axis=1) + 0.45 * weakest #0.55 and 0.45 weights are tuning choices
        #if the weakest line contributes to the average giving it 0.45 makes it count fo 63% of
        #final score.

        scores[weakest < 0.55] = 0 #rejects candidate if any lines go below 0.55 score
        best_index = int(np.argmax(scores))

        #saving best score, junction coordinate, and anchor pattern across both passes
        if scores[best_index] > best_score:
            best_score = scores[best_index]
            best_junction = points[best_index]
            best_offset = offset

    return best_junction, best_offset


def find_two_face_split(silhouette, edges):
    if len(silhouette) != 6:
        return None

    width, height = cv2.boundingRect(silhouette)[2:]
    cube_size = min(width, height)
    tolerance = max(2.0, 0.03 * cube_size)
    edge_distance = cv2.distanceTransform(cv2.bitwise_not(edges), cv2.DIST_L2, 5)
    fractions = np.linspace(0.08, 0.94, 48)
    best_support = 0.55
    best_face = None

    for index in range(3):
        start = silhouette[index]
        end = silhouette[index + 3]
        samples = start[None, :] + (end - start)[None, :] * fractions[:, None]
        pixels = np.rint(samples).astype(np.int32)
        distances = edge_distance[pixels[:, 1], pixels[:, 0]]
        support = float(np.exp(-np.square(distances / tolerance)).mean())
        if support <= best_support:
            continue

        first_face = np.array(
            [silhouette[index], silhouette[(index + 1) % 6],
             silhouette[(index + 2) % 6], silhouette[(index + 3) % 6]],
            dtype=np.int32,
        )
        second_face = np.array(
            [silhouette[(index + 3) % 6], silhouette[(index + 4) % 6],
             silhouette[(index + 5) % 6], silhouette[index]],
            dtype=np.int32,
        )
        faces = [
            face for face in (first_face, second_face)
            if cv2.isContourConvex(face)
        ]
        if not faces:
            continue

        best_support = support
        best_face = max(faces, key=cv2.contourArea)

    return best_face


def order_corners(corners):

    #image based ordering:
    corners = corners.astype(np.float32)
    offsets = corners - corners.mean(axis=0)
    angles = np.arctan2(offsets[:, 1], offsets[:, 0])
    ordered = corners[np.argsort(angles)]
    start = np.argmin(ordered[:, 0] + ordered[:, 1])

    return np.roll(ordered, -int(start), axis=0)


def detect_outline(image):
    
    #preparing image and finding silhoutte
    height, width = image.shape[:2]
    scale = min(1.0, 640 / max(height, width))
    working_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = cv2.resize(image, working_size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 10, 100)
    
    silhouette = find_cube_silhouette(gray)

    if silhouette is None:
        return None, edges

    #defining which corners belong to once face
    if len(silhouette) == 4:
        face = silhouette
    elif len(silhouette) == 6:
        junction, offset = find_seam_junction(silhouette, edges)
        faces = []
        if junction is not None:
            #Visible faces have three consecutive silhouette corners and the shared junction.
            for i in range(offset, offset + 6, 2):
                candidate = np.array([
                    silhouette[i % 6], silhouette[(i + 1) % 6],
                    silhouette[(i + 2) % 6], junction,
                ], dtype=np.int32)
                if cv2.isContourConvex(candidate):
                    faces.append(candidate)

        if faces:
            face = max(faces, key=cv2.contourArea)
        else:
            face = find_two_face_split(silhouette, edges)
            if face is None:
                return None, edges
    else:
        return None, edges

    original_scale = np.array([width / working_size[0], height / working_size[1]])
    return order_corners(face) * original_scale, edges


def main():
    parser = argparse.ArgumentParser(description="Detect one Rubik's Cube face outline.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outline_output"))
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        parser.exit(1, f"Could not read {args.image}\n")

    corners, edges = detect_outline(image)
    args.output.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(args.output / "edges.png"), edges):
        parser.exit(1, "Could not save the edge map.\n")
    if corners is None:
        parser.exit(1, f"No face outline found. See {args.output / 'edges.png'}\n")

    #draw the detected outline and number the corners on a copy of the photo:
    preview = image.copy()
    points = np.rint(corners).astype(np.int32)
    cv2.polylines(preview, [points], True, (0, 255, 0), 3, cv2.LINE_AA)
    for number, (x, y) in enumerate(points, start=1):
        cv2.circle(preview, (x, y), 5, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(preview, str(number), (x + 7, y - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 80, 0), 2, cv2.LINE_AA)

    if not cv2.imwrite(str(args.output / "face_outline.png"), preview):
        parser.exit(1, "Could not save the outline overlay.\n")
    print("Face corners (x, y):", points.tolist())
    print(f"Saved: {args.output / 'edges.png'}")
    print(f"Saved: {args.output / 'face_outline.png'}")


if __name__ == "__main__":
    main()
