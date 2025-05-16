# -*- coding: utf-8 -*-
# Author: Bruno Costa <up202004966@fe.up.pt>

"""
Birds Eye View (BEV) postprocessor
"""

import cv2
import numpy as np
from utils.pcd_utils import *
from utils.box_utils import *
from data_utils.post_processor.base_postprocessor import \
    BasePostprocessor

class BEVPostprocessor(BasePostprocessor):
    def __init__(self, postprocessor_params, train):
        super(BEVPostprocessor, self).__init__(postprocessor_params, train)
        self.width = self.params['args']['width']
        self.height = self.params['args']['height']
        self.image_size = (self.height, self.width)
        self.lidar_range = self.params['cav_lidar_range']  # Expecting (x_min, x_max, y_min, y_max, z_min, z_max)
        self.order = self.params['order']
        self.labels = None


    def project_labels_to_bev(self, object_stack, object_id_stack, ego_id):
        """
        Projects 3D bounding boxes onto a normalized 2D BEV image
        
        Parameters:
        - object_stack: List of object bounding boxes (N, 7) in (x, y, z, l, w, h, yaw, class) format.
        - object_id_stack: (N, 1) List of object IDs corresponding to bounding boxes.
        - ego_id: Ego vehicle ID (to exclude its own bounding box).
        
        Updates:
        - self.labels: Stores normalized 2D bounding boxes in BEV.
        """

        L1, W1, H1, L2, W2, H2 = self.lidar_range
        img_row, img_col = self.image_size  # Define based on BEV image size

        # Remove Ego vehicle detections if available
        object_stack, object_id_stack = self.process_labels(object_stack, object_id_stack, ego_id)

        bev_bboxes = []
        for obj_id, obj in zip(object_id_stack.flatten(), object_stack):
            if self.order == 'lwh':
                x, y, z, l, w, h, yaw, class_id = obj
            elif self.order == 'hwl':
                x, y, z, h, w, l, yaw, class_id = obj  

            # Compute 3D bounding box corner points
            corners_3d = boxes_to_corners_3d(obj.reshape(1, -1), self.order)  # Shape (1, 7)

            # Convert 3D corners to BEV image coordinates
            x_c, y_c, z_c = corners_3d[0, :, 0], corners_3d[0, :, 1], corners_3d[0, :, 2]

            # Convert to BEV pixel coordinates
            u = ((x_c - L1) / (L2 - L1) * img_col).astype(int)
            v = ((y_c - W1) / (W2 - W1) * img_row).astype(int)
            v = img_row - v  # Flip to align with image coordinates

            # Compute bounding box min/max
            x_min, x_max = np.min(u), np.max(u)
            y_min, y_max = np.min(v), np.max(v)

            # Normalize coordinates
            x_min_norm = x_min / img_col
            x_max_norm = x_max / img_col
            y_min_norm = y_min / img_row
            y_max_norm = y_max / img_row

            # Convert to YOLO format: (xc, yc, w, h)
            xc = (x_min_norm + x_max_norm) / 2.0
            yc = (y_min_norm + y_max_norm) / 2.0
            w = x_max_norm - x_min_norm
            h = y_max_norm - y_min_norm

            # Remove
            class_id = class_id - 1  # Ensure class_id is an integer

            # Append in YOLO format: (obj_id, xc, yc, w, h)
            bev_bboxes.append((class_id, xc, yc, w, h))

        # Save normalized projected 3D Bboxes
        self.labels = bev_bboxes


    def process_labels(self, object_stack, object_id_stack, ego_id):
        """
        Remove labels that belong to the ego vehicle and eliminate duplicate detections

        Parameters:
        - object_stack: List of detected object bounding boxes (N, 8), 
                        where each bbox is either (x, y, z, l, w, h, yaw) or (x, y, z, h, w, l, yaw, class).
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
        #mask = object_id_stack.flatten() != int(ego_id) 
        mask = object_id_stack.flatten() != np.inf
        filtered_object_stack = object_stack[mask]
        filtered_object_id_stack = object_id_stack[mask]

        # Remove duplicate bounding boxes
        unique_bboxes, unique_indices = np.unique(filtered_object_stack, axis=0, return_index=True)
        filtered_object_id_stack = filtered_object_id_stack[unique_indices]  # Keep corresponding unique IDs

        return unique_bboxes, filtered_object_id_stack


    def view_labels(self, bev_map=None):
        """
        Visualize 2D bounding boxes in the BEV image

        Parameters:
        - bev_map: Optional base image for visualization. If None, a black background is used.

        Returns:
        - labeled_image: The BEV image with drawn bounding boxes.
        """

        # Get Image Size
        img_row, img_col = self.image_size  # Use defined BEV image size

        # Initialize Background Image 
        if bev_map is None:
            labeled_image = np.zeros((img_row, img_col, 3), dtype=np.uint8)  # Black background
        else:
            # Convert BEV image to uint8 for visualization
            bev_map = np.copy(bev_map)  # Ensure modification doesn't affect original input

            # Normalize data for better visualization
            min_val = np.min(bev_map)
            max_val = np.max(bev_map)
            bev_map_normalized = ((bev_map - min_val)/(max_val - min_val) * 255).astype(np.uint8)

            # Get map image with gradient applied
            labeled_image = self.apply_gradient_map(bev_map_normalized)  # Use labeled_image instead of gradient_map

        # Draw Bounding Boxes & Labels
        for obj_id, xc, yc, w, h in self.labels:
            # Convert normalized center-format (xc, yc, w, h) back to (x_min, y_min, x_max, y_max)
            x_min = int((xc - w / 2) * self.width)
            x_max = int((xc + w / 2) * self.width)
            y_min = int((yc - h / 2) * self.height)
            y_max = int((yc + h / 2) * self.height)

            # Generate a unique color for each object ID
            if obj_id == 0:
                # Car
                color = (0, 255, 0)  # Green
            elif obj_id == 1:
                # Pedestrian
                color = (255, 0, 255) # Purple
            elif obj_id == 2:
                # Truck
                color = (0, 0, 255) # Red
            
            # Draw bounding box with a thicker line
            cv2.rectangle(labeled_image, (x_min, y_min), (x_max, y_max), color, 1)  # Increase thickness
            
        return labeled_image  # Ensure this is always defined
    

    @staticmethod
    def apply_gradient_map(map_data):
        """
        Create a colormap for gradient (using OpenCV's COLORMAP_JET which gives a blue to red gradient)

        Returns:
        gradient_map: (w, h) gradient map array from 0 to 255 
        """
        
        # Ensure the map is in the range [0, 255]
        map_normalized = np.clip(map_data, 0, 255).astype(np.uint8)
        
        # Apply the gradient using OpenCV's COLORMAP_JET
        # The 'JET' colormap ranges from blue (low values) to red (high values)
        gradient_map = cv2.applyColorMap(map_normalized, cv2.COLORMAP_JET)

        return gradient_map