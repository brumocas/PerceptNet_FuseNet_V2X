# -*- coding: utf-8 -*-
# Author: Bruno Costa <up202004966@fe.up.pt>

"""
Convert 3D lidar data to Gaussian Birds Eye View (GBEV) image
"""

import numpy as np
import os
import torch
import cv2
from utils.pcd_utils import *
from utils.box_utils import *
from data_utils.pre_processor.base_preprocessor import \
    BasePreprocessor


class GBEVPreprocessor(BasePreprocessor):
    def __init__(self, preprocess_params, train):
        super(GBEVPreprocessor, self).__init__(preprocess_params, train)
        self.width = self.params['args']['width']
        self.height = self.params['args']['height']
        self.image_size = (self.height, self.width)
        self.lidar_range = self.params['cav_lidar_range']  # Expecting (x_min, x_max, y_min, y_max, z_min, z_max)
        self.order = self.params['order']
        self.normalization_params = None


    def process_pcd_projection(self, pcd_points):
        """
        Create a GBEV projection given the PCD

        Parameters:
        - pcd_points: (N, 4) array of LiDAR points (x, y, z, intensity)

        Updates:
        - self.input: (N, 3) array of BEV projections maps (height_map, intensity_map, range_map)
        - self.mask_mask: (N) array of BEV projection mask
        """

        # Reset variables
        self.input = None
        self.input_mask = None
        self.mask = np.zeros((self.image_size[0], self.image_size[1]))
        self.height_max_map = np.zeros((self.image_size[0], self.image_size[1]))
        self.height_mean_map = np.zeros((self.image_size[0], self.image_size[1]))
        self.height_std_map = np.zeros((self.image_size[0], self.image_size[1]))

        # Remove the lidar points of the ego vehicle itself
        pcd_points = mask_ego_points(pcd_points)
        
        # Project BEV view
        self.project_points_to_bev_map(pcd_points)
        
        # Create an input to store the BEV projected data
        self.input = np.array([self.height_max_map, self.height_mean_map, self.height_std_map])
        self.input_mask = np.array([self.mask])

        # Normalize input data
        self.normalize()

        # Return dict with data
        return {
            "input": self.input
        }


    def project_points_to_bev_map(self, points):
        """
        Create a BEV projection given the PCD using only the height feature
        with three different statistical measures
        
        Parameters:
        - points: (N, 4) array of LiDAR points (x, y, z, intensity)
        
        Updates:
        - self.height_max_map: (w, h) array with the BEV map projection using height max as feature
        - self.height_mean_map: (w, h) array with the BEV map projection using height mean as feature
        - self.height_std_map: (w, h) array with the BEV map projection using height std as feature
        """

        L1, W1, H1, L2, W2, H2 = self.lidar_range
        img_row, img_col = self.image_size
        
        # Define scaling factors
        range_x = L2 - L1
        range_y = W2 - W1
        scale_x = img_col / range_x
        scale_y = img_row / range_y
        
        # Create an empty BEV map initialized to -inf for max calculations
        height_max_map = np.full((img_row, img_col), -np.inf)
        
        # For mean and std calculations, we need to collect all height points per cell
        height_values = {}
        
        # Compute BEV coordinates
        u = ((points[:, 0] - L1) * scale_x).astype(int)
        v = ((points[:, 1] - W1) * scale_y).astype(int)
        
        # Flip y-axis to align with image coordinates
        v = img_row - v
        
        # Ensure valid indices (within the map)
        mask = (u >= 0) & (u < img_col) & (v >= 0) & (v < img_row)
        
        # Apply the mask to filter points and extract feature values
        filtered_points = points[mask]  # Filter points using the mask
        u = u[mask]
        v = v[mask]
        
        height_feature = filtered_points[:, 2]
        
        # Initialize mask for occupied cells
        self.mask = np.zeros((img_row, img_col), dtype=np.uint8)
        
        # For each point, update max height and collect height values for mean and std
        for i in range(len(u)):
            # Cell coordinates
            cell = (v[i], u[i])
            
            # Update max height map
            height_max_map[cell] = max(height_max_map[cell], height_feature[i])
            
            # Collect all height values per cell for mean and std calculations
            if cell not in height_values:
                height_values[cell] = []
            height_values[cell].append(height_feature[i])
            
            # Mark cell as occupied
            self.mask[cell] = 1
        
        # Initialize mean and std maps with zeros
        height_mean_map = np.zeros((img_row, img_col))
        height_std_map = np.zeros((img_row, img_col))
        
        # Compute mean and std for each cell
        for cell, values in height_values.items():
            height_mean_map[cell] = np.mean(values)
            
            # Only compute std if we have more than one point
            if len(values) > 1:
                height_std_map[cell] = np.std(values)
            else:
                # For single-point cells, std is undefined, so we use 0
                height_std_map[cell] = 0
        
        # Remove -inf values in max height map
        height_max_map[height_max_map == -np.inf] = 0
        
        # Update class attributes
        self.height_max_map = height_max_map
        self.height_mean_map = height_mean_map
        self.height_std_map = height_std_map


    def view_map(self, map='max', outf='outf/', name=None):
        """
        Save GBEV maps
        
        Parameters:
        - map: (str) Desired map to visualize  ('max', 'mean', or 'std')
        - outf: (str) Output folder
        - name: (str) Image save name
        """

        # Ensure output directory exists
        os.makedirs(outf, exist_ok=True)

        if map == 'max':
            # Copy map
            max_map = np.copy(self.input[0])

            # Scale from 0 to 255
            max_map_normalized = (max_map  * 255).astype(np.uint8)

            # Apply gradient and save
            max_gradient_map = self.apply_gradient_map(max_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/height_max_map.png'
            cv2.imwrite(filename, max_gradient_map)

        elif map == 'mean':
            # Copy map
            mean_map = np.copy(self.input[1])
 
            # Scale from 0 to 255
            mean_map_normalized = (mean_map  * 255).astype(np.uint8)

            # Apply gradient and save
            mean_gradient_map = self.apply_gradient_map(mean_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/height_mean_map.png'
            cv2.imwrite(filename, mean_gradient_map)

        elif map == 'std':
            # Copy map
            std_map = np.copy(self.input[2])
            
            # Scale from 0 to 255
            std_map_normalized = (std_map  * 255).astype(np.uint8)

            # Apply gradient and save
            std_gradient_map = self.apply_gradient_map(std_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/height_std_map.png'
            cv2.imwrite(filename, std_gradient_map)


    def view_mask(self, outf='outf/', name=None):   
        """
        Save GBEV masks

        - 0 values → White
        - 1 values → Blue

        Parameters:
        outf : (str) Output folder where the images will be saved
        """

        # Ensure output directory exists
        os.makedirs(outf, exist_ok=True)

        # Select the correct map
        mask = np.copy(self.mask)
        filename = f'{outf}/{name}.png' if name else f'{outf}/mask.png'

        # Convert mask to 3-channel BGR image
        mask_image = np.ones((*mask.shape, 3), dtype=np.uint8) * 255  # Initialize white background

        # Apply blue color to mask (1 values)
        mask_image[mask == 1] = [255, 0, 0]  # Blue color in BGR

        # Save image
        cv2.imwrite(filename, mask_image)
       

    def normalize(self):
        """
        Normalize GBEV inputs using min-max scaling and update self.input
        
        Updates:
        self.input: (N, 3) Normalized input data from 0 to 1
        """
        
        if self.normalization_params is None:
            self.normalization_params = self.get_normalization_params()

        for i, data in enumerate(self.input):

            # Get feature name
            alias = self.alias(i)
            
            # Get min and max param values
            min_val = self.normalization_params[alias]["min"]  # Scalar min
            max_val = self.normalization_params[alias]["max"]  # Scalar max

            # Compute normalized data using min-max scaling
            if alias == 'height_std':
                normalized_data = np.clip((data) / (max_val - min_val + 1e-8), 0, 1)
            else:
                normalized_data = np.clip((data - min_val) / (max_val - min_val + 1e-8), 0, 1)
            
            # Ensure that self.mask[i] exists and is of the same shape as data.
            try:
                self.input[i] = np.where(self.input_mask, normalized_data, data)
            except Exception as e:
                raise ValueError(f"Error applying mask for index {i}: {e}")


    def get_normalization_params(self):
        """
        Compute min and max normalization parameters for each dataset feature
        
        Returns:
        dict: Dictionary with normalization parameters (min, max) for each feature
        """

        # TODO: Hardcoded values - Should be computed dynamically for your dataset

        L1, W1, H1, L2, W2, H2 = self.params["cav_lidar_range"]

        return {
                "height_max": {"min": H1, "max": H2}, 
                "height_mean": {"min": H1, "max": H2},
                "height_std": {"min": 0, "max": (H2 - H1)/2}
        }


    @staticmethod
    def alias(itr):
        """
        Assigns alias names based on index
        """
        alias_map = {0: 'height_max', 1: 'height_mean', 2:'height_std'}
        return alias_map.get(itr, f"feature_{itr}")  # Default to feature_X if unknown