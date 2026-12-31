"""

import cv2
import numpy as np

# Parameters for ChArUco board
ARUCO_DICT = cv2.aruco.DICT_4X4_50  # ArUco dictionary
SQUARES_X = 6                       # Number of squares horizontally
SQUARES_Y = 4                       # Number of squares vertically
SQUARE_LENGTH = 0.03               # 30mm squares (reduced for smaller A5 size)
MARKER_LENGTH = 0.015              # 15mm markers (half of square length)
DPI = 300                          # Print resolution

# A5 size in mm
WIDTH_MM = 148                     # A5 width
HEIGHT_MM = 210                    # A5 height
WIDTH_PX = int(WIDTH_MM * DPI / 25.4)
HEIGHT_PX = int(HEIGHT_MM * DPI / 25.4)

# Create dictionary and board
aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
board = cv2.aruco.CharucoBoard(
    size=(SQUARES_X, SQUARES_Y),
    squareLength=SQUARE_LENGTH,
    markerLength=MARKER_LENGTH,
    dictionary=aruco_dict
)

# Generate image with 10mm margin
margin_px = int(10 * DPI / 25.4)
img = board.generateImage(
    outSize=(WIDTH_PX, HEIGHT_PX),
    marginSize=margin_px
)

# Save as high-quality PNG
cv2.imwrite("charuco_board_A5.png", img, [cv2.IMWRITE_PNG_COMPRESSION, 0])

print(f"ChArUco board generated for A5 paper: {SQUARES_X}x{SQUARES_Y} grid")
print(f"Square size: {SQUARE_LENGTH*1000:.0f}mm, Marker size: {MARKER_LENGTH*1000:.0f}mm")
print(f"Saved as 300DPI PNG (A5 size: {WIDTH_MM}x{HEIGHT_MM}mm)")


"""
import cv2
import numpy as np

# Parameters (Updated for better calibration)
ARUCO_DICT = cv2.aruco.DICT_4X4_50  # Good compromise between size and reliability
SQUARES_X = 7                     # Number of squares horizontally (8x6 board)
SQUARES_Y = 10                     # Number of squares vertically
SQUARE_LENGTH = 0.04             # 40mm squares (better for 300mm workspace)
MARKER_LENGTH = 0.02                 # 20mm markers (half of square length)
DPI = 300                            # Print resolution

# Calculate image dimensions (A4 size at 300DPI: 2480x3508 pixels)
WIDTH_MM = 210                       # A4 width in mm
HEIGHT_MM = 297                      # A4 height in mm
WIDTH_PX = int(WIDTH_MM * DPI / 25.4)
HEIGHT_PX = int(HEIGHT_MM * DPI / 25.4)

# Create board
aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
board = cv2.aruco.CharucoBoard(
    size=(SQUARES_X, SQUARES_Y),
    squareLength=SQUARE_LENGTH,
    markerLength=MARKER_LENGTH,
    dictionary=aruco_dict
)

# Generate image with proper margins
img = board.generateImage(
    outSize=(WIDTH_PX, HEIGHT_PX),
    marginSize=int(10*DPI/25.4))  # 10mm margin

# Save as lossless PNG
cv2.imwrite("charuco_board.png", img, [cv2.IMWRITE_PNG_COMPRESSION, 0])

print(f"Charuco board generated: {SQUARES_X}x{SQUARES_Y} grid")
print(f"Square size: {SQUARE_LENGTH*1000:.0f}mm, Marker size: {MARKER_LENGTH*1000:.0f}mm")
print(f"Saved as 300DPI PNG (A4 size: {WIDTH_MM}x{HEIGHT_MM}mm)")
