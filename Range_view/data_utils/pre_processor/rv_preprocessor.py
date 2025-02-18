# -*- coding: utf-8 -*-
# Author: Bruno Costa <up202004966@fe.up.pt>

"""
Convert 3D lidar to RV
"""

import numpy as np
import torch
import cv2
from utils.pcd_utils import *
from utils.box_utils import *
from data_utils.pre_processor.base_preprocessor import \
    BasePreprocessor
from scipy.interpolate import griddata

class RVPreprocessor(BasePreprocessor):
    def __init__(self, preprocess_params, train):
        super(RVPreprocessor, self).__init__(preprocess_params, train)
        self.fov_up = self.params['args']['fov_up']
        self.fov_down = self.params['args']['fov_down']
        self.azimuth_resolution = self.params['args']['azimuth_resolution']
        self.height = self.params['args']['height']
        self.lidar_range = self.params['cav_lidar_range']
        self.width = int(np.floor(360/self.azimuth_resolution))
        self.order = self.params['order']
        self.inclination_angles = np.linspace(np.radians(self.fov_up), np.radians(self.fov_down), self.height) # Compute inclination angles for range-view bins
        self.input = None
        self.labels = None


    def process(self, pcd_points, object_stack, object_id_stack, ego_id):
        """
        Create a Range-View (RV) projection given the PCD and the 3D Objects

        Parameters:
        - pcd_points: (N, 4) array of LiDAR points (x, y, z, intensity).
        - object_stack: List of detected object bounding boxes (N, 7), 
                         where each bbox is either (x, y, z, l, w, h, yaw) or (x, y, z, h, w, l, yaw).
        - object_id_stack: (N, 1) List of object IDs corresponding to the bounding boxes.
        - ego_id: (String) Ego vehicle ID.
        """

        # Remove the lidar points of the ego vehicle itself.
        pcd_points = mask_ego_points(pcd_points)
        
        # Process PCD
        self.project_pcd(pcd_points)

        # Process Objects
        if object_stack is not None and object_id_stack is not None:
            object_stack = np.vstack(object_stack)
            # Ensure that object_stack is a 2D array (N, 1)
            object_id_stack = np.vstack(object_id_stack)
            # Get 2D RV masks and labels for each 3D object
            self.project_objects(object_stack, object_id_stack, ego_id)

        # Return dict with data
        return {
            "inputs": self.input,
            "labels": self.labels
        }
    

    def project_pcd(self, points):
        """
        Performs a Range-View (RV) projection with the given point cloud points

        Parameters:
        - points: (N, 4) array of LiDAR points (x, y, z, intensity).
        """

        # Extract x, y, z coordinates and intensity
        x, y, z, intensity = points[:, 0], points[:, 1], points[:, 2], points[:, 3]

        # Compute Euclidean distance (range)
        r = np.sqrt(x**2 + y**2 + z**2)

        # Compute azimuth angle in radians
        azimuth = np.arctan2(y, x)
        
        # Normalize azimuth to [0, 2π]
        azimuth = (azimuth + 2 * np.pi) % (2 * np.pi)

        # Compute point inclination
        xy_norm = np.sqrt(x**2 + y**2)  # 2D norm in the x-y plane
        point_inclination = np.arctan2(z, xy_norm)

        # Map inclination angles to rows
        row_indices = np.argmin(np.abs(point_inclination[:, np.newaxis] - self.inclination_angles[np.newaxis, :]), axis=1)

        # Map azimuth to columns
        col_indices = np.floor((azimuth / (2 * np.pi)) * self.width).astype(int)

        # Clip indices to image bounds
        row_indices = np.clip(row_indices, 0, self.height - 1)
        col_indices = np.clip(col_indices, 0, self.width - 1)

        # Initialize the range-view and intensity-view images
        range_view = np.full((self.height, self.width), np.inf, dtype=np.float32)
        intensity_view = np.zeros((self.height, self.width), dtype=np.float32)

        # Use advanced indexing to fill the range-view image with the nearest point's range
        np.minimum.at(range_view, (row_indices, col_indices), r)

        # Update intensity where the range value was updated
        valid_mask = range_view[row_indices, col_indices] == r
        intensity_view[row_indices[valid_mask], col_indices[valid_mask]] = intensity[valid_mask]

        # Replace infinite values in range_view with zero for visualization
        range_view[range_view == np.inf] = 0

        # RV image
        self.input = np.array([range_view, intensity_view])
      
    
    def project_objects(self, object_stack, object_id_stack, ego_id):
        """
        Projects 3D object bounding boxes to a normalized 2D Range-View (RV) image.

        Parameters:
        - object_stack: List of detected object bounding boxes (N, 7), 
                         where each bbox is either (x, y, z, l, w, h, yaw) or (x, y, z, h, w, l, yaw).
        - object_id_stack: (N, 1) List of object IDs corresponding to the bounding boxes.
        - ego_id: (String) Ego vehicle ID.

        Updates:
        - self.labels: Fills the labels list with the scene GT
        """

        # Remove Ego vehicle detections if available
        object_stack, object_id_stack = self.preprocess_labels(object_stack, object_id_stack, ego_id)
        
        # Project
        rv_bboxes = []
        for obj_id, obj in zip(object_id_stack.flatten(), object_stack):
            if self.order == 'lwh':
                x, y, z, l, w, h, yaw = obj
            elif self.order == 'hwl':
                x, y, z, h, w, l, yaw = obj  

            # Compute 3D bounding box corner points
            corners_3d = boxes_to_corners_3d(obj.reshape(1, -1), self.order)  # Ensure input shape (1, 7)

            # Convert 3D corners to RV image coordinates
            x_c, y_c, z_c = corners_3d[0, :, 0], corners_3d[0, :, 1], corners_3d[0, :, 2]

            azimuth = np.arctan2(y_c, x_c)
            azimuth = (azimuth + 2 * np.pi) % (2 * np.pi)  # Normalize to [0, 2π]

            # Compute inclination angles
            inclination = np.arctan2(z_c, np.sqrt(x_c**2 + y_c**2))  # Shape (8,)

            # Convert 3D points to RV row/column indices
            row_indices = np.argmin(np.abs(inclination[:, np.newaxis] - self.inclination_angles[np.newaxis, :]), axis=1)
            col_indices = np.floor((azimuth / (2 * np.pi)) * self.width).astype(int)

            # Clip indices
            row_indices = np.clip(row_indices, 0, self.height - 1)
            col_indices = np.clip(col_indices, 0, self.width - 1)

            # Compute 2D bounding box from projected 3D bounding box
            x_min, x_max = col_indices.min(), col_indices.max()
            y_min, y_max = row_indices.min(), row_indices.max()

            # Normalize the bounding box coordinates
            x_min_norm = x_min / self.width
            x_max_norm = x_max / self.width
            y_min_norm = y_min / self.height
            y_max_norm = y_max / self.height

            rv_bboxes.append((obj_id, x_min_norm, y_min_norm, x_max_norm, y_max_norm))

        # Save normalized projected 3D Bboxes
        self.labels = rv_bboxes
     

    def preprocess_labels(self, object_stack, object_id_stack, ego_id):
        """
        Remove labels that belong to the ego vehicle and eliminate duplicate detections.

        Parameters:
        - object_stack: List of detected object bounding boxes (N, 7), 
                         where each bbox is either (x, y, z, l, w, h, yaw) or (x, y, z, h, w, l, yaw).
        - object_id_stack: (N, 1) List of object IDs corresponding to the bounding boxes.
        - ego_id: (String) Ego vehicle ID.

        Returns:
        - filtered_object_stack: Filtered list of unique object bounding boxes.
        - filtered_object_id_stack: Corresponding filtered list of object IDs.
        """

        # Create a mask to remove the ego vehicle
        mask = object_id_stack.flatten() != int(ego_id)
        filtered_object_stack = object_stack[mask]
        filtered_object_id_stack = object_id_stack[mask]

        # Remove duplicate bounding boxes
        unique_bboxes, unique_indices = np.unique(filtered_object_stack, axis=0, return_index=True)
        filtered_object_id_stack = filtered_object_id_stack[unique_indices]  # Keep corresponding unique IDs

        return unique_bboxes, filtered_object_id_stack


    def shift(self, azimuth_shift_radians):
        """
        Shift a Range-View (RV) image and its associated labels horizontally based on an azimuth angle shift.

        Parameters:
        - azimuth_shift_radians: The azimuth angle shift in radians.

        Updates:
        - self.input: Shifts the range and intensity images.
        - self.labels: Adjusts bounding box positions accordingly.
        """
        height, width = self.input[0].shape

        assert self.height == height
        assert self.width == width

        # Calculate pixel shift
        pixel_shift = int((azimuth_shift_radians / (2 * np.pi)) * width)

        # Perform circular shift on input data
        self.input[0] = np.roll(self.input[0], pixel_shift, axis=1)  # Shift range
        self.input[1] = np.roll(self.input[1], pixel_shift, axis=1)  # Shift intensity

        # Adjust bounding box labels if available
        if hasattr(self, "labels"):
            if self.labels is not None:
                updated_labels = []
                for obj_id, x_min, y_min, x_max, y_max in self.labels:
                    # Shift x_min and x_max
                    x_min_new = (x_min * width + pixel_shift) % width
                    x_max_new = (x_max * width + pixel_shift) % width

                    # Ensure x_min < x_max after wrapping
                    if x_max_new < x_min_new:
                        x_min_new, x_max_new = x_max_new, x_min_new

                    # Normalize values back to range [0,1]
                    x_min_new /= width
                    x_max_new /= width

                    updated_labels.append((obj_id, x_min_new, y_min, x_max_new, y_max))

                self.labels = updated_labels  # Update labels with new positions


    def interpolate(self):
        """
        Interpolates missing (zero) values in a 3D stack of 2D LiDAR Range-View (RV) image.

        Updates:
        - self.input: Interpolates the 3D numpy data of the inputs.

        :Returns: 
        - self.input: Interpolated 3D numpy array.
        """

        for i in range(self.input.shape[0]):  # Iterate over each 2D range image
            range_image = self.input[i]  # Extract single 2D image
            h, w = range_image.shape
            x, y = np.meshgrid(np.arange(w), np.arange(h))  # Create grid coordinates

            # Identify valid (non-zero) points
            valid_mask = range_image > 0
            known_points = np.column_stack((x[valid_mask], y[valid_mask]))
            known_values = range_image[valid_mask]

            # Identify missing (zero) points
            missing_mask = range_image == 0
            missing_points = np.column_stack((x[missing_mask], y[missing_mask]))

            # Interpolate using 'linear' method from ['linear', 'nearest', 'cubic']
            interpolated_values = griddata(known_points, known_values, missing_points, method='linear')

            # Handle NaNs (if large gaps exist) by falling back to nearest neighbor interpolation
            if np.isnan(interpolated_values).any():
                fallback_values = griddata(known_points, known_values, missing_points, method='nearest')
                interpolated_values = np.where(np.isnan(interpolated_values), fallback_values, interpolated_values)

            # Fill in the missing values (modify the original array in place)
            range_image[missing_mask] = interpolated_values

        return self.input  # Return the modified array


    def view_map(self, colormap=None, smooth=False, resolution=255):
        """
        Convert a range-view (2D numpy array) to a map-like image using OpenCV.

        Parameters:
        - range_view: A 2D numpy array of shape (height, width) representing the range-view.
        - colormap: Optional colormap to apply. If None, a grayscale image is returned.

        Returns:
        - image: A numpy array representing the range-view map.
        """
        # Normalize range values to [0, resolution] for grayscale or colormap mapping
        range_image = cv2.normalize(self.input[0], None, 0, resolution, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        # Normalize range values to [0, resolution] for grayscale or colormap mapping
        intensity_image = cv2.normalize(self.input[1], None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

        if colormap is None:
            # Create a grayscale image
            range_image = range_image
            intensity_image = intensity_image
        elif colormap=="VIRIDIS":
            # Apply the colormap
            range_image = cv2.applyColorMap(range_image, cv2.COLORMAP_VIRIDIS)
            # Apply the colormap
            intensity_image = cv2.applyColorMap(intensity_image, cv2.COLORMAP_VIRIDIS)

        if smooth is True:
            # Close operation
            kernel = np.ones((3,3),np.uint8)
            range_image = cv2.morphologyEx(range_image, cv2.MORPH_CLOSE, kernel)
            intensity_image = cv2.morphologyEx(intensity_image, cv2.MORPH_CLOSE, kernel)
        
        return range_image, intensity_image
   

    def view_objects(self, base_image=None):
        """
        Visualize 2D bounding boxes in the Range-View (RV) image.

        Parameters:
        - base_image: Optional 2D/3D base image (e.g., range/intensity view). If None, a black background is used.

        Returns:
        - labeled_image: The visualization with object bounding boxes.
        """
        
        # --- Initialize Background Image ---
        if base_image is None:
            labeled_image = np.zeros((self.height, self.width, 3), dtype=np.uint8)  # Black background
        else:
            # Ensure base_image is uint8
            base_image = base_image.astype(np.uint8)

            # Convert grayscale to RGB if needed
            if len(base_image.shape) == 2:
                base_image = cv2.cvtColor(base_image, cv2.COLOR_GRAY2BGR)

            labeled_image = base_image.copy()

        # --- Draw Bounding Boxes & Labels ---
        for obj_id, x_min, y_min, x_max, y_max in self.labels:
            # Adjust label to the image
            # Convert normalized coordinates to pixel values
            x_min = int(x_min * self.width)
            x_max = int(x_max * self.width)
            y_min = int(y_min * self.height)
            y_max = int(y_max * self.height)

            # Check if the bounding box is too far horizontally
            if (x_max - x_min) > (self.width / 2):
                # Split into two rectangles
                # Rectangle 1: From x_min to the left border
                cv2.rectangle(labeled_image, (0, y_min), (x_min, y_max), (0, 255, 0), 1)  # Left part (Green box)
                
                # Rectangle 2: From x_max to the right border
                cv2.rectangle(labeled_image, (x_max, y_min), (self.width, y_max), (0, 255, 0), 1)  # Right part (Green box)
            else:
                # Draw the original bounding box if not too wide
                cv2.rectangle(labeled_image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 1)  # Green box

        return labeled_image