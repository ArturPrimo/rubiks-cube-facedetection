"""
File: reconstruct_cube.py
Project: Rubik's Cube Face Detection
Course: ECE 4554
Author: Marina Yamamoto Borges
Date: December 6, 2026
Description: Display the cube net and update it with detected face colors.
"""

import tkinter as tk
from tkinter import filedialog, messagebox

import cv2

from color_detector import detect_colors
from face_normalization import normalize_face
from face_outline import detect_outline

# Standard Rubik's Cube color palette
COLORS = {
    "red": "#B90000",  # Red
    "orange": "#FF5900",  # Orange
    "yellow": "#FFD500",  # Yellow
    "green": "#009B48",  # Green
    "blue": "#00BFFF",  # Blue
    "white": "#FFFFFF",  # White
}

# Grid coordinates for the middle tiles
FACE_LAYOUT = {
    "red": (3, 3), # Front
    "orange": (3, 9), # Back
    "yellow": (0, 3), # Up
    "green": (3, 6), # Right
    "blue": (3, 0), # Left
    "white": (6, 3), # Bottom
}

# Dimensions of the cube face grid and padding
CELL_SIZE = 45
PADDING = 20

# Cube state representation: each face is a 3x3 grid of color names, and it is updated as new faces are detected.
# Initial state: only each face's center tile is filled
cube_state = {
    face: [[face if r == 1 and c == 1 else None for c in range(3)] for r in range(3)]
    for face in COLORS
}

# Function to draw a single face on the canvas
def draw_face(canvas, face_state):
    center_color = face_state[1][1]
    row_off, col_off = FACE_LAYOUT[center_color]

    for r in range(3):
        for c in range(3):
            x1 = PADDING + (col_off + c) * CELL_SIZE
            y1 = PADDING + (row_off + r) * CELL_SIZE
            x2 = x1 + CELL_SIZE
            y2 = y1 + CELL_SIZE

            color_key = face_state[r][c]
            canvas.create_rectangle(
                x1, y1, x2, y2,
                fill=COLORS[color_key] if color_key is not None else "",
                outline="#111111",
                width=2,
            )

# Function to draw the entire cube net on the canvas
def draw_cube(canvas, cube_state):
    canvas.delete("all")
    for face_state in cube_state.values():
        draw_face(canvas, face_state)

# Function to update the cube state with a new detected face
def update_cube_from_face(canvas, color_grid):
    face_state = [
        [color_name for color_name in row]
        for row in color_grid
    ]
    face_key = face_state[1][1]
    cube_state[face_key] = face_state
    draw_cube(canvas, cube_state)
    return face_key

# Function to handle adding a new face from an image
def add_face_from_image(canvas, status_label):
    image_path = filedialog.askopenfilename(
        title="Select a cube face image",
        filetypes=(("Image files", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")),
    )
    if not image_path:
        return

    image = cv2.imread(image_path)
    if image is None:
        messagebox.showerror("Image error", "Could not read the selected image.")
        return

    corners, _ = detect_outline(image)
    if corners is None:
        messagebox.showerror("Face not found", "Could not detect a cube face in the image.")
        return

    normalized = normalize_face(image, corners)
    color_grid = detect_colors(normalized)
    face_key = update_cube_from_face(canvas, color_grid)
    status_label.config(text=f"Updated the {face_key} face.")

def main():
    root = tk.Tk()
    root.title("Rubik's Cube Viewer")

    # 12 columns wide x 9 rows tall to fit the cross layout
    width = PADDING * 2 + 12 * CELL_SIZE
    height = PADDING * 2 + 9 * CELL_SIZE

    # Create a canvas to draw the cube net
    canvas = tk.Canvas(root, width=width, height=height, bg="#333333")
    canvas.pack()

    controls = tk.Frame(root)
    controls.pack(fill="x")
    tk.Button( # Add a button to load a cube face image
        controls,
        text="Add face from image",
        command=lambda: add_face_from_image(canvas, status_label),
    ).pack(side="left", padx=10, pady=8)
    status_label = tk.Label(root, text="Choose an image of a cube face.")
    status_label.pack()

    draw_cube(canvas, cube_state) # Draw the initial cube state with only center tiles filled
    root.mainloop() # Start the Tkinter event loop to keep accepting user input and updating the display.

if __name__ == "__main__":
    main()