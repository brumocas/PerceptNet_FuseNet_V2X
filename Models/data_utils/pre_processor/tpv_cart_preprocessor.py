# -*- coding: utf-8 -*-
# Author: Bruno Costa <up202004966@fe.up.pt>

"""
Convert 3D lidar data to Range-View (RV) image
"""

import numpy as np
import torch
import cv2
from utils.pcd_utils import *
from utils.box_utils import *
from data_utils.pre_processor.base_preprocessor import BasePreprocessor
import matplotlib.pyplot as plt
import os

class TPVCartPreprocessor(BasePreprocessor):
    def __init__(self, preprocess_params, train):
        super(TPVCartPreprocessor, self).__init__(preprocess_params, train)
        self.width = self.params['args']['width']
        self.height = self.params['args']['height']
        self.image_size = (self.width, self.height)
        self.lidar_range = self.params['cav_lidar_range']  # Expecting (x_min, x_max, y_min, y_max, z_min, z_max)
        self.order = self.params['order']
        self.input = None
        self.normalization_params = None
        
    def process_pcd_projection(self, pcd_points):
        """
        Process LiDAR data into TPV projections.
        """
        pcd_points = mask_ego_points(pcd_points)  # Remove ego-vehicle points
        self.project_pcd(pcd_points)
        self.normalize()
        return {"input": self.input}


    def project_pcd(self, points):
        """
        Projects LiDAR points into three 2D planes (Top, Front, Side), with the (0, 0, 0) projection centered in the image.
        """
        assert points.shape[1] == 4, "Input must have shape (N, 4) [x, y, z, intensity]"

        # Extracting relevant components from points
        x = points[:, 0]
        y = points[:, 1]
        z = points[:, 2]

        # Scale the raw points to image resolution without normalization
        top_view = np.vstack((x, y)).T  # XY Plane (Top-down)
        front_view = np.vstack((x, z)).T  # XZ Plane (Front view)
        side_view = np.vstack((y, z)).T  # YZ Plane (Side view)

        # Directly map points to image coordinates (scale to image size)
        top_view = (top_view * np.array(self.image_size)).astype(int)  # Scale to image size
        front_view = (front_view * np.array(self.image_size)).astype(int)
        side_view = (side_view * np.array(self.image_size)).astype(int)

        # Ensure coordinates are within image bounds
        top_view = np.clip(top_view, 0, np.array(self.image_size) - 1)
        front_view = np.clip(front_view, 0, np.array(self.image_size) - 1)
        side_view = np.clip(side_view, 0, np.array(self.image_size) - 1)

        # Save dict with the inputs
        self.input = np.array([top_view, front_view, side_view])
        
    
    def normalize(self):
        """Normalize input projections using min-max scaling."""
        if self.normalization_params is None:
            self.normalization_params = self.get_normalization_params()

        for i, data in enumerate(self.input):
            alias = self.alias(i)
            min_val = self.normalization_params[alias]["min"]
            max_val = self.normalization_params[alias]["max"]
            self.input[i] = (data - min_val) / (max_val - min_val + 1e-8)
    
    def get_normalization_params(self):
        """Compute min and max values for normalization."""
        dict_params = {}
        for i, data in enumerate(self.input):
            valid_data = data[~np.isnan(data)]
            min_val = np.min(valid_data) if valid_data.size > 0 else 0.0
            max_val = np.max(valid_data) if valid_data.size > 0 else 1.0
            dict_params[self.alias(i)] = {"min": min_val, "max": max_val}
        return dict_params
    
    def alias(self, itr):
        """Assigns alias names based on index."""
        alias_map = {0: 'top_view', 1: 'front_view', 2: 'side_view'}
        return alias_map.get(itr, f"feature_{itr}")


    def view_tpv(self, outf):
        """
        Generates an image with TPV projections, displaying only points where the cell value is not zero using Matplotlib.
        """

        # Create blank images for each view (Top, Front, Side)
        top_img = np.ones((self.image_size[1], self.image_size[0], 3), dtype=np.uint8) * 255  # White background
        front_img = np.ones((self.image_size[1], self.image_size[0], 3), dtype=np.uint8) * 255
        side_img = np.ones((self.image_size[1], self.image_size[0], 3), dtype=np.uint8) * 255

        # Color for the points (Red in BGR format)
        color = (255, 0, 0)

        # Plot points on each of the views
        for i, input in enumerate(self.input):
            for point in input:
                x, y = point
                if 0 <= x < self.image_size[0] and 0 <= y < self.image_size[1]:  # Ensure points are within bounds
                    # Determine which image to plot the point on based on the index
                    if i == 0:
                        top_img[self.image_size[1] - 1 - y, x] = color  # Top view (flip y-axis for correct orientation)
                    elif i == 1:
                        front_img[self.image_size[1] - 1 - y, x] = color  # Front view
                    elif i == 2:
                        side_img[self.image_size[1] - 1 - y, x] = color  # Side view

        # Get file name prefix (remove extension if present)
        base_filename = outf.split('.')[0]

        # Save images with different suffixes for each view
        cv2.imwrite(f"{base_filename}_top.png", top_img)
        cv2.imwrite(f"{base_filename}_front.png", front_img)
        cv2.imwrite(f"{base_filename}_side.png", side_img)

