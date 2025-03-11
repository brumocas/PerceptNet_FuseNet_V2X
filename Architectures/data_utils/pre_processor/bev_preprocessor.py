# -*- coding: utf-8 -*-
# Author: Bruno Costa <up202004966@fe.up.pt>

"""
Convert 3D lidar data to Birds Eye View (BEV) image
"""

import numpy as np
import os
import torch
import cv2
from utils.pcd_utils import *
from utils.box_utils import *
from data_utils.pre_processor.base_preprocessor import \
    BasePreprocessor


class BEVPreprocessor(BasePreprocessor):
    def __init__(self, preprocess_params, train):
        super(BEVPreprocessor, self).__init__(preprocess_params, train)
        self.width = self.params['args']['width']
        self.height = self.params['args']['height']
        self.image_size = (self.height, self.width)
        self.lidar_range = self.params['cav_lidar_range']  # Expecting (x_min, x_max, y_min, y_max, z_min, z_max)
        self.order = self.params['order']
        self.normalization_params = None


    def process_pcd_projection(self, pcd_points):
        """
        Create a BEV projection given the PCD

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
        self.height_map = np.zeros((self.image_size[0], self.image_size[1]))
        self.intensity_map = np.zeros((self.image_size[0], self.image_size[1]))
        self.range_map = np.zeros((self.image_size[0], self.image_size[1]))

        # Remove the lidar points of the ego vehicle itself.
        pcd_points = mask_ego_points(pcd_points)
        
        # Project BEV view
        self.project_points_to_bev_map(pcd_points)
        
        # Create an input to store the TPV projected data
        self.input = np.array([self.height_map, self.intensity_map, self.range_map])
        self.input_mask = np.array([self.mask])

        # Normalize input data
        self.normalize()

        # Return dict with data
        return {
            "input": self.input
        }


    def project_points_to_bev_map(self, points):
        """
        Create a BEV projection given the PCD
        
        Parameters:
        - points: (N, 4) array of LiDAR points (x, y, z, intensity)
        
        Updates:
        - self.height_map: (w, h) array with the BEV map projection using height has feature
        - self.intensity_map: (w, h) array with the BEV map projection using intensity has feature
        - self.range_map: (w, h) array with the BEV map projection using range has feature
        """

        L1, W1, H1, L2, W2, H2 = self.lidar_range
        img_row, img_col = self.image_size
        
        # Define scaling factors
        range_x = L2 - L1
        range_y = W2 - W1
        scale_x = img_col / range_x
        scale_y = img_row / range_y
        
        # Create an empty BEV map initialized to -inf
        height_map = np.full((img_row, img_col), -np.inf)
        intensity_map = np.full((img_row, img_col), -np.inf)
        range_map = np.full((img_row, img_col), -np.inf)
        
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
        intensity_feature = filtered_points[:, 3]
        
        # Calculate range feature (Euclidean distance from origin to each point)
        range_feature = np.sqrt(filtered_points[:, 0]**2 + filtered_points[:, 1]**2 + filtered_points[:, 2]**2)
        
        # Set feature values for height map
        for i in range(len(u)):
            height_map[v[i], u[i]] = max(height_map[v[i], u[i]], height_feature[i])  # Use max feature if overlap occurs
        
        # Set feature values for intensity map
        for i in range(len(u)):
            intensity_map[v[i], u[i]] = max(intensity_map[v[i], u[i]], intensity_feature[i])  # Use max feature if overlap occurs
        
        # Set feature values for range map
        for i in range(len(u)):
            range_map[v[i], u[i]] = max(range_map[v[i], u[i]], range_feature[i])  # Use max feature if overlap occurs
        
        # Remove -inf values
        height_map[height_map == -np.inf] = 0
        intensity_map[intensity_map == -np.inf] = 0
        range_map[range_map == -np.inf] = 0 
        
        # Update values
        self.mask[v, u] = 1
        self.height_map = height_map
        self.intensity_map = intensity_map
        self.range_map = range_map


    def view_map(self, map='height', outf='outf/', name=None):
        """
        Save BEV maps
        
        Parameters:
        - map: (str) Desired map to visualize  ('height', 'intensity', or 'range')
        - outf: (str) Output folder
        - name: (str) Image save name
        """

        L1, W1, H1, L2, W2, H2 = self.lidar_range

        # Ensure output directory exists
        os.makedirs(outf, exist_ok=True)

        if map == 'height':
            # Copy map
            height_map = np.copy(self.height_map)

            # Adjust zeros in the data
            height_map[height_map == 0] = H1

            # Normalize data for better visualization
            min_val = np.min(height_map)
            max_val = np.max(height_map)
            height_map_normalized = ((height_map - min_val)/(max_val - min_val) * 255).astype(np.uint8)

            # Apply gradient and save
            height_gradient_map = self.apply_gradient_map(height_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/height_map.png'
            cv2.imwrite(filename, height_gradient_map)

        elif map == 'intensity':
            # Copy map
            intensity_map = np.copy(self.intensity_map)

            # Adjust zeros in the data
            intensity_map[intensity_map == 0] = 0.6196
 
            # Normalize data for better visualization
            min_val = np.min(intensity_map)
            max_val = np.max(intensity_map)
            intensity_map_normalized = ((intensity_map - min_val)/(max_val - min_val) * 255).astype(np.uint8)

            # Apply gradient and save
            intensity_gradient_map = self.apply_gradient_map(intensity_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/intensity_map.png'
            cv2.imwrite(filename, intensity_gradient_map)

        elif map == 'range':
            # Copy map
            range_map = np.copy(self.range_map)

            # Adjust zeros in the data
            range_map[range_map == 0] = 0

            # Normalize data for better visualization
            min_val = np.min(range_map)
            max_val = np.max(range_map)
            range_map_normalized = ((range_map - min_val)/(max_val - min_val) * 255).astype(np.uint8)
            
            # Apply gradient and save
            range_gradient_map = self.apply_gradient_map(range_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/range_map.png'
            cv2.imwrite(filename, range_gradient_map)


    def view_mask(self, outf='outf/', name=None):   
        """
        Save BEV masks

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
       

    @staticmethod
    def apply_gradient_map(map_data):
        """
        Create a colormap for gradient (using OpenCV's COLORMAP_JET which gives a blue to red gradient)

        Returns:
        gradient_map: (w, h) gradient map array from 0 to 255 
        """

        # Ensure the map is in the range [0, 255]
        map_normalized = np.clip(map_data, 0, 255).astype(np.uint8)
        
        # The 'JET' colormap ranges from blue (low values) to red (high values)
        gradient_map = cv2.applyColorMap(map_normalized, cv2.COLORMAP_JET)

        return gradient_map
    

    def normalize(self):
        """
        Normalize BEV inputs using min-max scaling and update self.input
        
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
                "height": {"min": H1, "max": H2}, 
                "intensity": {"min": 0.6196, "max": 0.9922},
                "range": {"min": 0.0, "max": 120.0}
        }


    @staticmethod
    def alias(itr):
        """
        Assigns alias names based on index
        """
        alias_map = {0: 'height', 1: 'intensity', 2:'range'}
        return alias_map.get(itr, f"feature_{itr}")  # Default to feature_X if unknown