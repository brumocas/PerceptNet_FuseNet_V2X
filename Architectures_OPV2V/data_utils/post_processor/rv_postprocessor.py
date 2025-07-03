# -*- coding: utf-8 -*-
# Author: Bruno Costa <up202004966@fe.up.pt>

"""
Range-View (RV) postprocessor
"""

import cv2
import numpy as np
from utils.pcd_utils import *
from utils.box_utils import *
from data_utils.post_processor.base_postprocessor import \
    BasePostprocessor

class RVPostprocessor(BasePostprocessor):
    def __init__(self, postprocessor_params, train):
        super(RVPostprocessor, self).__init__(postprocessor_params, train)
        self.fov_up = self.params['args']['fov_up']
        self.fov_down = self.params['args']['fov_down']
        #self.azimuth_resolution = self.params['args']['azimuth_resolution']
        self.height = self.params['args']['height']
        self.aux_height = self.params['args']['height']
        self.lidar_range = self.params['cav_lidar_range']
        self.width = self.params['args']['width']
        self.order = self.params['order']
        self.inclination_angles = np.linspace(np.radians(self.fov_up), np.radians(self.fov_down), self.height) # Compute inclination angles for range-view bins
        self.labels = None


    def process_labels_projection(self, object_stack, object_id_stack, ego_id):
        """
        Process 3D object bounding boxes to a normalized 2D Range-View (RV) image, 
        correctly handling azimuth singularities and possible Range-View (RV) image shifts.

        Parameters:
        - object_stack: List of detected object bounding boxes (N, 7), 
                        where each bbox is either (x, y, z, l, w, h, yaw) or (x, y, z, h, w, l, yaw).
        - object_id_stack: (N, 1) List of object IDs corresponding to the bounding boxes.
        - ego_id: (String) Ego vehicle ID.

        Updates:
        - self.labels: Stores the normalized 2D bounding boxes.
        """

        # Project 3D Objects data to 2D Range-View (RV) image
        self.project_labels(object_stack, object_id_stack, ego_id)

        # Shift labels
        self.shift_labels(self.params['shift'])

        # Split wrapped Bboxs
        self.split_wrapped_bboxes()

        # Labels from (x_min, y_min, x_max, y_max) to (xc, yc, w, h)
        self.change_labels_format()

        return {'labels': self.labels}
    

    def project_labels(self, object_stack, object_id_stack, ego_id):
        """
        Projects 3D object bounding boxes to a normalized 2D Range-View (RV) image, 
        correctly handling azimuth singularities.

        Parameters:
        - object_stack: List of detected object bounding boxes (N, 7), 
                        where each bbox is either (x, y, z, l, w, h, yaw) or (x, y, z, h, w, l, yaw).
        - object_id_stack: (N, 1) List of object IDs corresponding to the bounding boxes.
        - ego_id: (String) Ego vehicle ID.

        Updates:
        - self.labels: Stores the normalized 2D bounding boxes.
        """

        # Remove Ego vehicle detections if available
        object_stack, object_id_stack = self.process_labels(object_stack, object_id_stack, ego_id)
        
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

            # Handle azimuth wrap-around correctly
            x_min, x_max = self.circular_min_max(col_indices, self.width)
            y_min, y_max = row_indices.min(), row_indices.max()  # No wrap-around in y direction

            # Handle exchange min and max in circular calculation
            if x_max < x_min:
                temp = x_max
                x_max = x_min
                x_min = temp

            # Normalize the bounding box coordinates
            x_min_norm = x_min / self.width
            x_max_norm = x_max / self.width
            y_min_norm = y_min / self.height
            y_max_norm = y_max / self.height

            # Only using car or background for class detection
            class_id = 0

            # Save Bboxes
            rv_bboxes.append((class_id, x_min_norm, y_min_norm, x_max_norm, y_max_norm))

        # Save normalized projected 3D Bboxes
        self.labels = rv_bboxes


    def circular_min_max(self, values, max_value):
        """Computes min and max correctly in a circular space."""
        sorted_values = np.sort(values)
        gaps = np.diff(sorted_values, append=sorted_values[0] + max_value)

        # If the largest gap is larger than half the space, the bounding box wraps around
        split_idx = np.argmax(gaps)
        if gaps[split_idx] > max_value / 2:
            return sorted_values[(split_idx + 1) % len(sorted_values)], sorted_values[split_idx]
        return sorted_values.min(), sorted_values.max()


    def process_labels(self, object_stack, object_id_stack, ego_id):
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
        
        # Ensure that object_stack is a 2D array (N, 1)
        object_stack = np.vstack(object_stack)
        # Ensure that object_id_stack is a 2D array (N, 1)
        object_id_stack = np.vstack(object_id_stack)

        # Create a mask to remove the ego vehicle
        mask = object_id_stack.flatten() != int(ego_id)
        filtered_object_stack = object_stack[mask]
        filtered_object_id_stack = object_id_stack[mask]

        # Remove duplicate bounding boxes
        unique_bboxes, unique_indices = np.unique(filtered_object_stack, axis=0, return_index=True)
        filtered_object_id_stack = filtered_object_id_stack[unique_indices]  # Keep corresponding unique IDs

        return unique_bboxes, filtered_object_id_stack


    def shift_labels(self, azimuth_shift_radians):
        """
        Shift a Range-View (RV) associated labels horizontally based on an azimuth angle shift.

        Parameters:
        - azimuth_shift_radians: The azimuth angle shift in radians.

        Updates:
        - self.labels: Adjusts bounding box positions accordingly.
        """

        # Calculate pixel shift
        pixel_shift = int((azimuth_shift_radians / (2 * np.pi)) * self.width)

        # Adjust bounding box labels if available
        if hasattr(self, "labels"):
            if self.labels is not None:
                updated_labels = []
                for obj_id, x_min, y_min, x_max, y_max in self.labels:
                    # Shift x_min and x_max
                    x_min_new = (x_min * self.width + pixel_shift) % self.width
                    x_max_new = (x_max * self.width + pixel_shift) % self.width

                    # Ensure x_min < x_max after wrapping
                    if x_max_new < x_min_new:
                        x_min_new, x_max_new = x_max_new, x_min_new

                    # Normalize values back to range [0,1]
                    x_min_new /= self.width
                    x_max_new /= self.width

                    updated_labels.append((obj_id, x_min_new, y_min, x_max_new, y_max))

                self.labels = updated_labels  # Update labels with new positions


    def split_wrapped_bboxes(self):
        """
        Splits bounding boxes that are split in the range image due to azimuth wrap-around.
        If a bounding box width is greater than half of the image width, it's split into two.
        
        Updates:
        - self.labels: List of normalized 2D bounding boxes (handling azimuth wrap-around).
        """
        new_labels = []

        for obj_id, x_min, y_min, x_max, y_max in self.labels:
            if (x_max - x_min) > (0.5):  # Check if bbox spans more than half the image width (normalized scale)
                # Split into two boxes
                new_labels.append((obj_id, 0.0, y_min, x_min, y_max))  # First part (leftmost)
                new_labels.append((obj_id, x_max, y_min, 1.0, y_max))  # Second part (rightmost)
            else:
                new_labels.append((obj_id, x_min, y_min, x_max, y_max))
        
        self.labels = new_labels  # Update labels with the corrected bounding boxes


    def change_labels_format(self):
        """
        Converts bounding box format from (x_min, y_min, x_max, y_max) to (xc, yc, w, h).
        
        Updates:
        - self.labels: List of normalized 2D            
            x_min = xc
            x_max = w
            y_min = yc
            y_max = h bounding boxes.
        """
        new_labels = []

        for obj_id, x_min, y_min, x_max, y_max in self.labels:
            # Compute new format
            xc = (x_min + x_max) / 2  # Center x
            yc = (y_min + y_max) / 2  # Center y
            w = x_max - x_min  # Width
            h = y_max - y_min  # Height

            new_labels.append((obj_id, xc, yc, w, h))
        
        self.labels = new_labels  # Update labels with transformed bounding boxes


    def view_labels(self, base_image=None):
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
        for obj_id, xc, yc, w, h in self.labels:
            # Convert normalized center-format (xc, yc, w, h) back to (x_min, y_min, x_max, y_max)
            x_min = int((xc - w / 2) * self.width)
            x_max = int((xc + w / 2) * self.width)
            y_min = int((yc - h / 2) * self.height)
            y_max = int((yc + h / 2) * self.height)

            # Draw the original bounding box (Green box)
            cv2.rectangle(labeled_image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 1)

        return labeled_image
