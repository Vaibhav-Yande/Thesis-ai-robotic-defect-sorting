from pathlib import Path

import numpy as np
import cv2

class CoordinateTransformer:
    def __init__(self, homography_file=str(Path(__file__).resolve().parent / "homography.npy")):
        self.H = None
        self.homography_file = homography_file

    def load_homography(self):
        """Load saved homography matrix."""
        try:
            self.H = np.load(self.homography_file)
            print("[INFO] Loaded homography from", self.homography_file)
        except Exception as e:
            raise FileNotFoundError(f"Homography file not found: {e}")

    def pixel_to_world(self, pixel_point):
        """
        Transform pixel (u,v) to world (X,Y) using homography.
        Input: (u, v) pixel coordinates
        Output: (X, Y) real-world coordinates in mm
        """
        if self.H is None:
            raise ValueError("Homography not loaded. Call load_homography().")

        point = np.array([ [pixel_point[0], pixel_point[1]] ], dtype="float32")
        point = np.array([point])

        world_point = cv2.perspectiveTransform(point, self.H)
        X, Y = world_point[0][0]
        return (float(X), float(Y))

    def pixel_to_robot(self, pixel_point, offset=(0,0), table_height=0):
        """
        Convert pixel to robot frame with offset calibration.
        offset: (offset_x, offset_y) in mm between world sheet origin and robot base
        table_height: fixed Z height (mm) of the table
        """
        X, Y = self.pixel_to_world(pixel_point)
        Xr = X + offset[0]
        Yr = Y + offset[1]
        return (Xr, Yr, table_height)
