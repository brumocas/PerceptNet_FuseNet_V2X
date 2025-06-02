# -*- coding: utf-8 -*-
# Author: Bruno Costa <up202004966@fe.up.pt>

"""
Convert 3D lidar data to encoded as 1D Guassian distribution
"""

import numpy as np
import os
import torch
import cv2
from utils.pcd_utils import *
from utils.box_utils import *
from data_utils.pre_processor.base_preprocessor import \
    BasePreprocessor


class G1DPreprocessor(BasePreprocessor):
    def __init__(self, preprocess_params, train):
        super(G1DPreprocessor, self).__init__(preprocess_params, train)
        self.width = self.params['args']['width']
        self.height = self.params['args']['height']
        self.image_size = (self.height, self.width)
        self.lidar_range = self.params['cav_lidar_range']  # Expecting (x_min, x_max, y_min, y_max, z_min, z_max)
        self.order = self.params['order']
        self.normalization_params = None


    def process_pcd_projection(self, pcd_points):
        """
        Create a Guassian 1D projection given the PCD

        Parameters:
        - pcd_points: (N, 4) array of LiDAR points (x, y, z, intensity)

        Updates:
        - self.input: (N, 6) array of BEV projections maps (Max, Mean, Std, Skewness, Kurtosis, Density)
        - self.mask_mask: (N) array of BEV projection mask
        """

        # Reset variables
        self.input = []
        self.input_mask = []

        # Remove the lidar points of the ego vehicle itself
        pcd_points = mask_ego_points(pcd_points)

        # Split the PCD points into subsets based on the z coordinate
        max, mean, std, skew, kurtosis, density, mask = self.project_points_to_bev_map(pcd_points)

        # Convert input and mask to numpy arrays
        self.input = np.array([max, mean, std, skew, kurtosis, density])
        self.input_mask = np.array([mask])

        # Normalize input data
        self.normalize()

        # Return dict with data
        return {
            "input": self.input
        }
    

    def project_points_to_bev_map(self, points):
        """
        Create a BEV projection given the PCD using only the height feature
        and compute the mean, std, skewness, kurtosis, and density for each cell.
        
        Parameters:
        - points: (N, 4) array of LiDAR points (x, y, z, intensity)
        
        Returns:
        - height_max_map: (w, h) array with the BEV map projection using height max as feature
        - height_mean_map: (w, h) array with the BEV map projection using height mean as feature
        - height_std_map: (w, h) array with the BEV map projection using height std as feature
        - height_skew_map: (w, h) array with the BEV map projection using height skewness as feature
        - height_kurtosis_map: (w, h) array with the BEV map projection using height kurtosis as feature
        - density_map: (w, h) array with the BEV map projection using density as feature
        - occupancy_mask: (w, h) array indicating occupied cells (1 for occupied, 0 for free)
        """

        L1, W1, H1, L2, W2, H2 = self.lidar_range
        img_row, img_col = self.image_size
        
        # Define scaling factors
        range_x = L2 - L1
        range_y = W2 - W1
        scale_x = img_col / range_x
        scale_y = img_row / range_y
        
        # Create empty BEV maps
        height_max_map = np.full((img_row, img_col), -np.inf)
        height_mean_map = np.zeros((img_row, img_col))
        height_std_map = np.zeros((img_row, img_col))
        height_skew_map = np.zeros((img_row, img_col))
        height_kurtosis_map = np.zeros((img_row, img_col))
        density_map = np.zeros((img_row, img_col))
        
        # Initialize occupancy mask for occupied cells
        occupancy_mask = np.zeros((img_row, img_col), dtype=np.uint8)
        
        # For statistical calculations, we need to collect all height points per cell
        height_values = {}
        
        # Compute BEV coordinates
        u = ((points[:, 0] - L1) * scale_x).astype(int)
        v = ((points[:, 1] - W1) * scale_y).astype(int)
        
        # Flip y-axis to align with image coordinates
        v = img_row - v
        
        # Ensure valid indices (within the map)
        valid_indices = (u >= 0) & (u < img_col) & (v >= 0) & (v < img_row)
        
        # Apply the mask to filter points and extract feature values
        filtered_points = points[valid_indices]
        u = u[valid_indices]
        v = v[valid_indices]
        
        height_feature = filtered_points[:, 2]
        
        # For each point, update max height and collect height values for statistics
        for i in range(len(u)):
            # Cell coordinates
            cell = (v[i], u[i])
            
            # Update max height map
            height_max_map[cell] = max(height_max_map[cell], height_feature[i])
            
            # Collect all height values per cell for statistical calculations
            if cell not in height_values:
                height_values[cell] = []
            height_values[cell].append(height_feature[i])
            
            # Mark cell as occupied
            occupancy_mask[cell] = 1
        
        # Compute RAW statistics for each occupied cell (NO NORMALIZATION)
        for cell, values in height_values.items():
            values_array = np.array(values)
            n_points = len(values_array)
            
            # Mean (raw height values)
            height_mean_map[cell] = np.mean(values_array)
            
            # Standard deviation (raw)
            if n_points > 1:
                height_std_map[cell] = np.std(values_array, ddof=1)
            else:
                height_std_map[cell] = 0
            
            # Skewness (raw)
            if n_points > 2 and height_std_map[cell] > 0:
                mean_val = height_mean_map[cell]
                std_val = height_std_map[cell]
                normalized_values = (values_array - mean_val) / std_val
                height_skew_map[cell] = np.mean(normalized_values ** 3)
            else:
                height_skew_map[cell] = 0
            
            # Kurtosis (raw excess kurtosis)
            if n_points > 3 and height_std_map[cell] > 0:
                mean_val = height_mean_map[cell]
                std_val = height_std_map[cell]
                normalized_values = (values_array - mean_val) / std_val
                height_kurtosis_map[cell] = np.mean(normalized_values ** 4) - 3
            else:
                height_kurtosis_map[cell] = 0
            
            # Density (raw point count per cell)
            density_map[cell] = n_points
        
        # Remove -inf values in max height map
        height_max_map[height_max_map == -np.inf] = 0
        
        return height_max_map, height_mean_map, height_std_map, height_skew_map, height_kurtosis_map, density_map, occupancy_mask


    def view_map(self, map='bev', outf='outf/', name=None):
        """
        Save G1D BEV map
        
        Parameters:
        - map: (str) Desired map to visualize (Max, Mean, Std, Skewness, Kurtosis, Density).
        - outf: (str) Output folder
        - name: (str) Image save name
        """

        # Ensure output directory exists
        os.makedirs(outf, exist_ok=True)

        if map == 'Max':
            # Copy map
            max_map = np.copy(self.input[0])

            # Scale from 0 to 255
            max_map_normalized = (max_map * 255).astype(np.uint8)

            # Apply gradient and save
            max_gradient_map = self.apply_gradient_map(max_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/max.png'
            cv2.imwrite(filename, max_gradient_map)

        elif map == 'Mean':
            # Copy map
            mean_map = np.copy(self.input[1])

            # Scale from 0 to 255
            mean_map_normalized = (mean_map * 255).astype(np.uint8)

            # Apply gradient and save
            mean_gradient_map = self.apply_gradient_map(mean_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/mean.png'
            cv2.imwrite(filename, mean_gradient_map)   

        elif map == 'Std':
            # Copy map
            std_map = np.copy(self.input[2])

            # Scale from 0 to 255
            std_map_normalized = (std_map * 255).astype(np.uint8)

            # Apply gradient and save
            std_gradient_map = self.apply_gradient_map(std_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/std.png'
            cv2.imwrite(filename, std_gradient_map)   

        elif map == 'Skew':
            # Copy map
            skew_map = np.copy(self.input[3])

            # Scale from 0 to 255
            skew_map_normalized = (skew_map * 255).astype(np.uint8)

            # Apply gradient and save
            skew_gradient_map = self.apply_gradient_map(skew_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/skew.png'
            cv2.imwrite(filename, skew_gradient_map)

        elif map == 'Kurtosis':
            # Copy map
            kurtosis_map = np.copy(self.input[4])

            # Scale from 0 to 255
            kurtosis_map_normalized = (kurtosis_map * 255).astype(np.uint8)

            # Apply gradient and save
            kurtosis_gradient_map = self.apply_gradient_map(kurtosis_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/kurtosis.png'
            cv2.imwrite(filename, kurtosis_gradient_map)

        elif map == 'Density':
            # Copy map
            density_map = np.copy(self.input[5])

            # Scale from 0 to 255
            density_map_normalized = (density_map * 255).astype(np.uint8)

            # Apply gradient and save
            density_gradient_map = self.apply_gradient_map(density_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/density.png'
            cv2.imwrite(filename, density_gradient_map)   



    def view_mask(self, outf='outf/', name=None):   
        """
        Save FPV masks perspectives

        - 0 values → White
        - 1 values → Blue

        Parameters:
        outf : (str) Output folder where the images will be saved
        """

        # Get mask
        mask = self.input_mask[0]

        # Convert mask to 3-channel BGR image
        mask_image = np.ones((*mask.shape, 3), dtype=np.uint8) * 255  # Initialize white background

        # Apply blue color to mask (1 values)
        mask_image[mask == 1] = [255, 0, 0]  # Blue color in BGR

        # Filename for saving the mask image
        if name:
            filename = f'{outf}/{name}.png'
        else:
            filename = f'{outf}/mask.png'

        # Save image
        cv2.imwrite(filename, mask_image)

       
    def normalize(self):
        """
        Normalize GBEV inputs using min-max scaling and update self.input
        
        Updates:
        self.input: (N, 6) Normalized input data from 0 to 1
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
                "max": {"min": H1, "max": H2}, 
                "mean": {"min": H1, "max": H2},
                "std": {"min": 0.0, "max": (H2 - H1)/2},
                "skew": {"min": 0.0, "max": 7.995}, 
                "kurtosis": {"min": 0.0, "max": 125.54}, 
                "density": {"min": 1.0, "max": 822}, 
                #"skew": {"min": 0.0, "max": 3}, 
                #"kurtosis": {"min": 0.0, "max": 5}, 
                #"density": {"min": 1.0, "max": 500}
        }


    @staticmethod
    def alias(itr):
        """
        Assigns alias names based on index

        """
        alias_map = {0:'max', 1:'mean', 2:'std', 3:'skew', 4:'kurtosis', 5:'density'}
        return alias_map.get(itr, f"feature_{itr}")  # Default to feature_X if unknown