'''
takes  square image from detect_face.py, and splits into
3x3 grid. Reads a small patch at center of each cell. Takes 
median pixel color in each patch so the sample is less affected by borders.
Output: nine color mmeasurements, for 9 different cells.
'''