import numpy as np
import cv2
import glob
import os
import json

# Updated configuration for your ACTUAL Charuco board (7x10 squares)
CHARUCO_SQUARES_X = 7        # Number of squares horizontally (7)
CHARUCO_SQUARES_Y = 10       # Number of squares vertically (10)
CHARUCO_SQUARE_LENGTH = 0.04 # Length of each square in meters (40mm)
CHARUCO_MARKER_LENGTH = 0.02 # Length of markers in meters (20mm)

def create_charuco_board():
    """Create and save Charuco board pattern matching your printed version"""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.CharucoBoard(
        (CHARUCO_SQUARES_X, CHARUCO_SQUARES_Y),
        CHARUCO_SQUARE_LENGTH,
        CHARUCO_MARKER_LENGTH,
        dictionary
    )
    
    # Generate and save board image (A4 size at 300 DPI)
    img = board.generateImage((2480, 3508))
    cv2.imwrite("charuco_board_a4.png", img)
    print("Charuco board (7x10) saved as charuco_board_a4.png")
    return board, dictionary

def calibrate_camera(board, dictionary, camera_index=0, num_images=15):
    """Perform camera calibration using Charuco board"""
    # Arrays to store calibration data
    all_corners = []
    all_ids = []
    all_obj_points = []  # Store object points for each valid image
    
    # Initialize camera
    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    
    print("\nCamera Calibration Process")
    print("==========================")
    print(f"Using {CHARUCO_SQUARES_X}x{CHARUCO_SQUARES_Y} Charuco Board")
    print("1. Use your printed 7x10 Charuco board")
    print("2. Mount it on a rigid, flat surface")
    print("3. Show it to the camera from different angles and distances")
    print(f"4. Press 'c' to capture calibration images (need at least {num_images})")
    print("5. Press 'q' when done capturing")
    
    image_count = 0
    while image_count < num_images:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture frame")
            break
            
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect markers
        detector = cv2.aruco.CharucoDetector(board)
        charucoCorners, charucoIds, markerCorners, markerIds = detector.detectBoard(gray)
        
        # Draw detected markers if found
        if charucoCorners is not None and charucoIds is not None and len(charucoCorners) > 3:
            # Draw the Charuco board
            cv2.aruco.drawDetectedCornersCharuco(frame, charucoCorners, charucoIds)
            
            # Add text instructions
            status = f"Markers found! Captured: {image_count}/{num_images}"
            cv2.putText(frame, status, (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Show capture instruction
            cv2.putText(frame, "Press 'c' to capture", (20, 80), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        else:
            cv2.putText(frame, "No markers detected", (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.putText(frame, "Move board to different position", (20, 80), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # Display the frame
        cv2.imshow("Camera Calibration", frame)
        key = cv2.waitKey(1) & 0xFF
        
        # Capture image on 'c' press
        if key == ord('c') and charucoCorners is not None and charucoIds is not None:
            # Get the object points for the entire board
            obj_points = board.getChessboardCorners()
            
            # Match detected IDs with object points
            corners_for_ids = []
            obj_points_for_ids = []
            
            for i, corner_id in enumerate(charucoIds):
                corner_id_val = corner_id[0]  # Unpack from array
                if corner_id_val < len(obj_points):
                    corners_for_ids.append(charucoCorners[i])
                    obj_points_for_ids.append(obj_points[corner_id_val])
            
            if len(corners_for_ids) > 4:  # Need at least 4 points
                # Convert to numpy arrays
                corners_np = np.array(corners_for_ids, dtype=np.float32)
                obj_points_np = np.array(obj_points_for_ids, dtype=np.float32)
                
                # Store data
                all_corners.append(corners_np)
                all_ids.append(charucoIds)
                all_obj_points.append(obj_points_np)
                
                image_count += 1
                print(f"Captured image {image_count}/{num_images}")
                print(f"  - Detected {len(corners_for_ids)}/{len(obj_points)} points")
                
                # Flash effect to confirm capture
                flash = frame.copy()
                cv2.rectangle(flash, (0, 0), (frame.shape[1], frame.shape[0]), (0, 255, 0), 50)
                cv2.imshow("Camera Calibration", flash)
                cv2.waitKey(100)
            else:
                print("Not enough valid points detected (min 4 required)")
        
        # Quit on 'q' press
        elif key == ord('q'):
            break
    
    # Release camera
    cap.release()
    cv2.destroyAllWindows()
    
    # Check if we have enough images
    if len(all_corners) < 5:
        print(f"Error: Only {len(all_corners)} images captured. Need at least 5 for calibration.")
        return None, None, None
    
    print("\nCalibrating camera...")
    print(f"Using {len(all_corners)} images with detected points")
    
    # Get image size from last captured frame
    img_size = gray.shape[::-1]
    
    # Perform camera calibration
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        all_obj_points, 
        all_corners, 
        img_size, 
        None, 
        None,
        flags=cv2.CALIB_FIX_ASPECT_RATIO + cv2.CALIB_FIX_K3 + cv2.CALIB_ZERO_TANGENT_DIST
    )
    
    # Calculate reprojection error
    mean_error = 0
    for i in range(len(all_obj_points)):
        img_points2, _ = cv2.projectPoints(
            all_obj_points[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs
        )
        error = cv2.norm(all_corners[i], img_points2, cv2.NORM_L2) / len(img_points2)
        mean_error += error
    
    mean_error /= len(all_obj_points)
    print(f"Calibration complete! Reprojection error: {mean_error:.4f} pixels")
    print("Camera Matrix:\n", camera_matrix)
    print("Distortion Coefficients:\n", dist_coeffs)
    
    # Save calibration images for reference
    os.makedirs("calibration_images", exist_ok=True)
    for i in range(len(all_corners)):
        # We don't have the actual images saved, so skip this
        pass
    
    return camera_matrix, dist_coeffs, rvecs, tvecs


def save_calibration(filename, camera_matrix, dist_coeffs):
    """Save calibration data to JSON file"""
    calibration_data = {
        "camera_matrix": camera_matrix.tolist(),
        "dist_coeffs": dist_coeffs.tolist()
    }
    
    with open(filename, 'w') as f:
        json.dump(calibration_data, f)
    
    print(f"Calibration data saved to {filename}")

def test_undistortion(camera_matrix, dist_coeffs, camera_index=0):
    """Test undistortion on live camera feed"""
    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    
    print("\nTesting undistortion - Press 'q' to exit")

# ... (save_calibration, load_calibration, test_undistortion functions remain the same) ...

if __name__ == "__main__":
    # Step 1: Create Charuco board matching your printed version
    board, dictionary = create_charuco_board()
    
    # Step 2: Calibrate camera
    camera_matrix, dist_coeffs, rvecs, tvecs = calibrate_camera(board, dictionary)
    
    if camera_matrix is not None:
        # Step 3: Save calibration data
        save_calibration("camera_calibration.json", camera_matrix, dist_coeffs)
        
        # Step 4: Test undistortion
        test_undistortion(camera_matrix, dist_coeffs)
        
        print("\nCalibration process completed successfully!")
        print("Use the 'camera_calibration.json' file in your main application")
    else:
        print("\nCalibration failed. Please try again with more images.")