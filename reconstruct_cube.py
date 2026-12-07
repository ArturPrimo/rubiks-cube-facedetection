'''
Assemble the six predicted faces into a cube diagram and save. 
'''

import tkinter as tk

# Standard Rubik's Cube color palette
COLORS = {
    "W": "#FFFFFF",  # White
    "Y": "#FFD500",  # Yellow
    "B": "#0051BA",  # Blue
    "R": "#C41E3A",  # Red
    "G": "#009E60",  # Green
    "O": "#FF5800",  # Orange
}

# Grid coordinates for the middle tiles
FACE_LAYOUT = {
    "Y": (0, 3), # Up
    "W": (6, 3), # Bottom
    "B": (3, 0), # Left
    "R": (3, 3), # Front
    "G": (3, 6), # Right
    "O": (3, 9), # Back
}

CELL_SIZE = 45
PADDING = 20

# Initial state: only each face's center tile is filled
cube_state = {
    face: [[face if r == 1 and c == 1 else None for c in range(3)] for r in range(3)]
    for face in COLORS
}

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
                x1,
                y1,
                x2,
                y2,
                fill=COLORS[color_key] if color_key is not None else "",
                outline="#111111",
                width=2,
            )

def draw_initial_cube(canvas, cube_state):
    canvas.delete("all")
    for face_state in cube_state.values():
        draw_face(canvas, face_state)

root = tk.Tk()
root.title("Rubik's Cube Viewer")

# 12 columns wide x 9 rows tall to fit the cross layout
width = PADDING * 2 + 12 * CELL_SIZE
height = PADDING * 2 + 9 * CELL_SIZE

canvas = tk.Canvas(root, width=width, height=height, bg="#333333")
canvas.pack()

draw_initial_cube(canvas, cube_state)
root.mainloop()