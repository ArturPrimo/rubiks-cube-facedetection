# Rubik’s Cube Face Detection

This project takes a photo of a Rubik’s Cube, identifies one visible face, straightens it into a square, and outputs its nine sticker colors as a 3×3 matrix. The Tkinter interface uses face predictions to update a six-face cube net.

## Setup

Use Python 3.9 or later. Open a terminal in the project root and install the dependencies in your active virtual environment.

```powershell
python -m pip install opencv-python numpy
```

Put the input photo in `data/`. The commands below use `data/Rubiks_cube_scrambled.jpg`. All paths are relative to the project root.

## Pipeline workflow

### 1. Detect the face outline

```powershell
python face_outline.py data/Rubiks_cube_scrambled.jpg
```

The script estimates the cube silhouette and uses the edge map to locate one visible face. When it finds a face, it prints four corner coordinates in the original photo.

- `outline_output/edges.png` shows the black-and-white Canny edge map.
- `outline_output/face_outline.png` shows the detected outline and its numbered corners.

### 2. Normalize the selected face

```powershell
python face_normalization.py data/Rubiks_cube_scrambled.jpg
```

Pass the original photo again. This script calls the outline detector and uses the four corners to straighten the face into a 300 × 300-pixel color image. An empty `results/` folder starts with `results/normalized1.png`. Each later run uses the number after the highest existing suffix. The script prints the saved path.

### 3. Detect the nine sticker colors

```powershell
python color_detector.py results/normalized1.png
```

Use the filename printed in step 2. This script divides the square face into a 3×3 grid, samples the center of each cell, and compares the median color with six reference colors in Lab. It prints the predicted color matrix and saves it next to the input image as `results/normalized1_colors.json`.

Each inner list represents one row of the face. Rows are ordered top to bottom, and colors within each row are ordered left to right.

## Cube visualization

The Tkinter interface in `reconstruct_cube.py` draws each face as a 3×3 grid and arranges all six faces into a cube net. After an image is processed, the detected center sticker identifies which face to update. The interface stores the nine predicted colors in that face of the cube state and redraws the display.

## Project paths

| Path | Contents |
| --- | --- |
| `data/` | Original cube photos |
| `outline_output/` | Edge maps and outline previews |
| `results/` | Normalized face images and their JSON color matrices |

## Sample image credit

Mike Gonzalez (TheCoffee), [*Rubiks cube scrambled.jpg*](https://commons.wikimedia.org/wiki/File:Rubiks_cube_scrambled.jpg), Wikimedia Commons, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).