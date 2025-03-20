# -*- coding: utf-8 -*-
# Author: Bruno Costa <up202004966@fe.up.pt>

"""
Convert 3D lidar data to Two-Perspective View (TwoPV) representation
"""

import numpy as np
import os
import torch
import cv2
from utils.pcd_utils import *
from utils.box_utils import *
from data_utils.pre_processor.base_preprocessor import \
    BasePreprocessor


class TwoPVPreprocessor(BasePreprocessor):
    def __init__(self, preprocess_params, train):
        super(TwoPVPreprocessor, self).__init__(preprocess_params, train)
        self.width = self.params['args']['width']
        self.height = self.params['args']['height']
        self.image_size = (self.height, self.width)
        self.lidar_range = self.params['cav_lidar_range']  # Expecting (x_min, x_max, y_min, y_max, z_min, z_max)
        self.order = self.params['order']
        self.normalization_params = None
        self.aux_resol = self.params['aux_resolution']


    def process_pcd_projection(self, pcd_points):
        """
        Create a Two-View-Perspective (TwoPV) projection given the PCD

        Parameters:
        - pcd_points: (N, 4) array of LiDAR points (x, y, z, intensity)

        Updates:
        - self.input: (N, 3) array of TPV projections maps (front_map, side_map)
        - self.input_mask: (N, 3) array of TPV projections masks (front_mask, side_mask)
        """

        # Reset variables
        self.input = None
        self.input_mask = None
        self.front_mask = np.zeros((self.image_size[0], self.image_size[1]))
        self.front_map = np.zeros((self.image_size[0], self.image_size[1]))
        self.side_mask = np.zeros((self.image_size[0], self.image_size[1]))
        self.side_map = np.zeros((self.image_size[0], self.image_size[1]))

        # Remove the lidar points of the ego vehicle itself.
        pcd_points = mask_ego_points(pcd_points)
        
        # Project front view
        self.project_points_to_front_map(pcd_points)

        # Project side view
        self.project_points_to_side_map(pcd_points)

        # Create an input to store the TPV projected data
        #self.input = np.array([self.bev_map, self.front_map, self.side_map])
        #self.input_mask = np.array([self.bev_mask, self.front_mask, self.side_mask])
        self.input = np.array([self.front_map, self.side_map])
        self.input_mask = np.array([self.front_mask, self.side_mask])

        # Normalize input data
        self.normalize()

        # Return dict with data
        return {
            "input": self.input
        }
    
    
    def project_points_to_front_map(self, points):
        """
        Create a FRONT (y, z) projection given the PCD

        Parameters:
        - points: (N, 4) array of LiDAR points (x, y, z, intensity)

        Updates:
        - self.front_map: (w, h) array with the FRONT map projection
        - self.front_mask: (w, h) array with the FRONT mask projection
        """

        L1, W1, H1, L2, W2, H2 = self.lidar_range
        img_row, img_col = self.image_size
        img_row_aux = self.aux_resol  # Temporary reduced row size

        # Define scaling factors
        range_y = W2 - W1
        range_z = H2 - H1
        scale_y = img_col / range_y
        scale_z = img_row_aux / range_z  # Use img_row_aux instead of img_row

        # Create an empty front map initialized to -inf
        front_map = np.full((img_row_aux, img_col), -np.inf)

        # Compute front-view coordinates
        u = ((points[:, 1] - W1) * scale_y).astype(int)
        v = ((points[:, 2] - H1) * scale_z).astype(int)

        # Flip y-axis to align with image coordinates
        v = img_row_aux - v  # Use img_row_aux here

        # Ensure valid indices (within the map)
        mask = (u >= 0) & (u < img_col) & (v >= 0) & (v < img_row_aux)

        # Apply the mask to filter points and extract intensity
        filtered_points = points[mask]
        u = u[mask]
        v = v[mask]

        # Extract distance values for the filtered points
        feature = filtered_points[:, 0] 

        # Set intensity values for the front map (Max intensity or distance of the point to the projection)
        for i in range(len(u)):
            front_map[v[i], u[i]] = max(front_map[v[i], u[i]], feature[i])  # Use max feature if overlap occurs  

        # Remove -inf values
        front_map[front_map == -np.inf] = 0

        # **Pad with zeros** to match `img_row`
        padding_size = img_row - img_row_aux
        self.front_map = np.pad(front_map, ((0, padding_size), (0, 0)), mode='constant', constant_values=0)

        # Ensure `front_mask` is updated
        self.front_mask[v, u] = 1


    def project_points_to_side_map(self, points):
        """
        Create a SIDE (x, z) projection given the PCD

        Parameters:
        - points: (N, 4) array of LiDAR points (x, y, z, intensity)

        Updates:
        - self.side_map: (w, h) array with the SIDE map projection
        - self.side_mask: (w, h) array with the SIDE mask projection
        """

        L1, W1, H1, L2, W2, H2 = self.lidar_range
        img_row, img_col = self.image_size
        img_row_aux = self.aux_resol  # Temporary reduced row size

        # Define scaling factors
        range_x = L2 - L1
        range_z = H2 - H1
        scale_x = img_col / range_x
        scale_z = img_row_aux / range_z  # Use img_row_aux instead of img_row

        # Create an empty side map initialized to -inf
        side_map = np.full((img_row_aux, img_col), -np.inf)

        # Compute side-view coordinates
        u = ((points[:, 0] - L1) * scale_x).astype(int)
        v = ((points[:, 2] - H1) * scale_z).astype(int)

        # Flip y-axis to align with image coordinates
        v = img_row_aux - v  # Use img_row_aux here

        # Ensure valid indices (within the map)
        mask = (u >= 0) & (u < img_col) & (v >= 0) & (v < img_row_aux)

        # Apply the mask to filter points and extract intensity
        filtered_points = points[mask]
        u = u[mask]
        v = v[mask]

        # Extract distance values for the filtered points
        feature = filtered_points[:, 1]  

        # Set intensity values for the side map (Max intensity or distance of the point)
        for i in range(len(u)):
            side_map[v[i], u[i]] = max(side_map[v[i], u[i]], feature[i])  # Use max feature if overlap occurs  

        # Remove -inf values
        side_map[side_map == -np.inf] = 0

        # **Pad with zeros** to match `img_row`
        padding_size = img_row - img_row_aux
        self.side_map = np.pad(side_map, ((0, padding_size), (0, 0)), mode='constant', constant_values=0)

        # Ensure `side_mask` is updated
        self.side_mask[v, u] = 1


    def view_map(self, map='front', outf='outf/', name=None):
        """
        Save TwoPV perspectives
        
        Parameters:
        - map: (str) Desired map to visualize  ('front', or 'side').
        - outf: (str) Output folder
        - name: (str) Image save name
        """

        # Ensure output directory exists
        os.makedirs(outf, exist_ok=True)

        if map == 'front':
            # Copy map
            front_map = np.copy(self.input[0])
            
            # Scale from 0 to 255
            front_map_normalized = (front_map * 255).astype(np.uint8)

            # Apply gradient and save
            front_gradient_map = self.apply_gradient_map(front_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/front_map.png'
            cv2.imwrite(filename, front_gradient_map)

        elif map == 'side':
            # Copy map
            side_map = np.copy(self.input[1])
            
            # Scale from 0 to 255
            side_map_normalized = (side_map * 255).astype(np.uint8)
            
            # Apply gradient and save
            side_gradient_map = self.apply_gradient_map(side_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/side_map.png'
            cv2.imwrite(filename, side_gradient_map)


    def view_mask(self, map='front', outf='outf/'):   
        """
        Save TwoPV masks

        - 0 values → White
        - 1 values → Blue

        Parameters:
        map : (str) Desired map to visualize ('front', or 'side')
        outf : (str) Output folder where the images will be saved
        """

        # Select the correct map
        if map == 'front':
            mask = np.copy(self.front_mask)
            filename = f'{outf}front_mask.png'
        elif map == 'side':
            mask = np.copy(self.side_mask)
            filename = f'{outf}side_mask.png'
        else:
            raise ValueError("Invalid map type. Choose from 'front', or 'side'.")

        # Convert mask to 3-channel BGR image
        mask_image = np.ones((*mask.shape, 3), dtype=np.uint8) * 255  # Initialize white background

        # Apply blue color to mask (1 values)
        mask_image[mask == 1] = [255, 0, 0]  # Blue color in BGR

        # Save image
        cv2.imwrite(filename, mask_image)


    def normalize(self):
        """
        Normalize TwoPV inputs using min-max scaling and update self.input
        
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
            
            # Ensure that self.input_mask[i] exists and is of the same shape as data.
            try:
                self.input[i] = np.where(self.input_mask[i], normalized_data, data)
            except Exception as e:
                raise ValueError(f"Error applying input_mask for index {i}: {e}")


    def get_normalization_params(self):
        """
        Compute min and max normalization parameters for each dataset feature
        
        Returns:
        dict: Dictionary with normalization parameters (min, max) for each feature
        """

        # TODO: Hardcoded values - Should be computed dynamically for your dataset

        L1, W1, H1, L2, W2, H2 = self.params["cav_lidar_range"]

        return {
            # Normalization params for distance 
                "front": {"min": W1, "max": W2},
                "side": {"min": L1, "max": L2}
        }
    
    
    @staticmethod
    def alias(itr):
        """
        Assigns alias names based on index
        
        """
        alias_map = {0: 'front', 1:'side'}
        return alias_map.get(itr, f"feature_{itr}")  # Default to feature_X if unknown