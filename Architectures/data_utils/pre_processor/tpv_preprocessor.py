# -*- coding: utf-8 -*-
# Author: Bruno Costa <up202004966@fe.up.pt>

"""
Convert 3D lidar data to Tri-Perspective View (TPV) representation
"""

import numpy as np
import os
import torch
import cv2
from utils.pcd_utils import *
from utils.box_utils import *
from data_utils.pre_processor.base_preprocessor import \
    BasePreprocessor


class TPVPreprocessor(BasePreprocessor):
    def __init__(self, preprocess_params, train):
        super(TPVPreprocessor, self).__init__(preprocess_params, train)
        self.width = self.params['args']['width']
        self.height = self.params['args']['height']
        self.image_size = (self.height, self.width)
        self.lidar_range = self.params['cav_lidar_range']  # Expecting (x_min, x_max, y_min, y_max, z_min, z_max)
        self.order = self.params['order']
        self.normalization_params = None
        self.aux_resol = self.params['aux_resolution']


    def process_pcd_projection(self, pcd_points):
        """
        Create a Tri-View-Perspective (TPV) projection given the PCD

        Parameters:
        - pcd_points: (N, 4) array of LiDAR points (x, y, z, intensity)

        Updates:
        - self.input: (N, 3) array of TPV projections maps (bev_map, front_map, side_map)
        - self.input_mask: (N, 3) array of TPV projections masks (bev_mask, front_mask, side_mask)
        """

        # Reset variables
        self.input = None
        self.input_mask = None
        self.bev_mask = np.zeros((self.image_size[0], self.image_size[1]))
        self.bev_map = np.zeros((self.image_size[0], self.image_size[1]))
        self.front_mask = np.zeros((self.image_size[0], self.image_size[1]))
        self.front_map = np.zeros((self.image_size[0], self.image_size[1]))
        self.side_mask = np.zeros((self.image_size[0], self.image_size[1]))
        self.side_map = np.zeros((self.image_size[0], self.image_size[1]))

        # Remove the lidar points of the ego vehicle itself.
        pcd_points = mask_ego_points(pcd_points)
        
        # Project bev view
        self.project_points_to_bev_map(pcd_points)
        
        # Project front view
        self.project_points_to_front_map(pcd_points)

        # Project side view
        self.project_points_to_side_map(pcd_points)

        # Create an input to store the TPV projected data
        self.input = np.array([self.bev_map, self.front_map, self.side_map])
        self.input_mask = np.array([self.bev_mask, self.front_mask, self.side_mask])

        # Normalize input data
        self.normalize()

        # Return dict with data
        return {
            "input": self.input
        }


    def project_points_to_bev_map(self, points):
        """
        Create a BEV (x, y) projection given the PCD

        Parameters:
        - points: (N, 4) array of LiDAR points (x, y, z, intensity)

        Updates:
        - self.bev_map: (w, h) array with the BEV map projection
        - self.bev_mask: (w, h) array with the BEV mask projection
        """

        L1, W1, H1, L2, W2, H2 = self.lidar_range
        img_row, img_col = self.image_size

        # Define scaling factors
        range_x = L2 - L1
        range_y = W2 - W1
        scale_x = img_col / range_x
        scale_y = img_row / range_y

        # Create an empty BEV map initialized to -inf
        bev_map = np.full((img_row, img_col), -np.inf)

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

        # Calculate Euclidean distance from the LIDAR origin (L1, W1, H1) if distance is desired
        feature = filtered_points[:, 2]

        # Set feature values for the BEV map (Max intensity or distance of the point to the projection)
        for i in range(len(u)):
            bev_map[v[i], u[i]] = max(bev_map[v[i], u[i]], feature[i])  # Use max feature if overlap occurs

        # Remove -inf values
        bev_map[bev_map == -np.inf] = 0

        # Update values
        self.bev_mask[v, u] = 1
        self.bev_map = bev_map


    def project_points_to_front_map(self, points):
        """
        Create a FRONT (y, z) projection given the PCD with split visualization for positive/negative x values

        Parameters:
        - points: (N, 4) array of LiDAR points (x, y, z, intensity)

        Updates:
        - self.front_map: (w, h) array with the FRONT map projection
        - self.front_mask: (w, h) array with the FRONT mask projection
        """

        L1, W1, H1, L2, W2, H2 = self.lidar_range
        img_row, img_col = self.image_size
        img_row_aux = self.aux_resol  # Temporary reduced row size

        # We'll create a front map with twice the auxiliary height to separate pos/neg values
        half_height = img_row_aux // 2
        
        # Define scaling factors
        range_y = W2 - W1
        range_z = H2 - H1
        scale_y = img_col / range_y
        scale_z = half_height / range_z  # Scale to half the height

        # Create an empty front map initialized to -inf
        front_map = np.full((img_row_aux, img_col), -np.inf)
        front_mask = np.zeros((img_row_aux, img_col), dtype=np.uint8)

        # Compute front-view coordinates
        u = ((points[:, 1] - W1) * scale_y).astype(int)
        v = ((points[:, 2] - H1) * scale_z).astype(int)

        # Flip y-axis to align with image coordinates
        v = half_height - v  # Scale to half the height

        # Separate positive and negative x values
        pos_mask = points[:, 0] >= 0
        neg_mask = ~pos_mask
        
        # Process positive x values (top half)
        pos_points = points[pos_mask]
        pos_u = u[pos_mask]
        pos_v = v[pos_mask]
        
        # Process negative x values (bottom half)
        neg_points = points[neg_mask]
        neg_u = u[neg_mask]
        neg_v = v[neg_mask] + half_height  # Offset to bottom half
        
        # Ensure valid indices for positive values
        pos_valid = (pos_u >= 0) & (pos_u < img_col) & (pos_v >= 0) & (pos_v < half_height)
        pos_u = pos_u[pos_valid]
        pos_v = pos_v[pos_valid]
        pos_feature = pos_points[pos_valid, 0]
        
        # Ensure valid indices for negative values
        neg_valid = (neg_u >= 0) & (neg_u < img_col) & (neg_v >= half_height) & (neg_v < img_row_aux)
        neg_u = neg_u[neg_valid]
        neg_v = neg_v[neg_valid]
        neg_feature = neg_points[neg_valid, 0]
        
        # Set values for positive features (top half)
        for i in range(len(pos_u)):
            front_map[pos_v[i], pos_u[i]] = max(front_map[pos_v[i], pos_u[i]], pos_feature[i])
            front_mask[pos_v[i], pos_u[i]] = 1
        
        # Set values for negative features (bottom half)
        for i in range(len(neg_u)):
            front_map[neg_v[i], neg_u[i]] = -max(front_map[neg_v[i], neg_u[i]], abs(neg_feature[i]))
            front_mask[neg_v[i], neg_u[i]] = 1
        
        # Remove -inf values
        front_map[front_map == -np.inf] = 0

        # **Pad with zeros** to match `img_row`
        padding_size = img_row - img_row_aux
        self.front_map = np.pad(front_map, ((0, padding_size), (0, 0)), mode='constant', constant_values=0)
        self.front_mask = np.pad(front_mask, ((0, padding_size), (0, 0)), mode='constant', constant_values=0)


    def project_points_to_side_map(self, points):
        """
        Create a SIDE (x, z) projection given the PCD with split visualization for positive/negative y values
        
        Parameters:
        - points: (N, 4) array of LiDAR points (x, y, z, intensity)
        
        Updates:
        - self.side_map: (w, h) array with the SIDE map projection
        - self.side_mask: (w, h) array with the SIDE mask projection
        """
        
        L1, W1, H1, L2, W2, H2 = self.lidar_range
        img_row, img_col = self.image_size
        img_row_aux = self.aux_resol  # Temporary reduced row size
        
        # Split the image into top half (positive y) and bottom half (negative y)
        half_height = img_row_aux // 2
        
        # Define scaling factors
        range_x = L2 - L1
        range_z = H2 - H1
        scale_x = img_col / range_x
        scale_x = 1.2 * scale_x
        scale_z = half_height / range_z  # Scale to half the height
        
        # Create an empty side map initialized to -inf and empty mask
        side_map = np.full((img_row_aux, img_col), -np.inf)
        side_mask = np.zeros((img_row_aux, img_col), dtype=np.uint8)
        
        # Compute side-view coordinates
        u = ((points[:, 0] - L1) * scale_x).astype(int)
        v = ((points[:, 2] - H1) * scale_z).astype(int)
        
        # Flip y-axis to align with image coordinates
        v = half_height - v  # Scale to half the height
        
        # Separate positive and negative y values
        pos_mask = points[:, 1] >= 0
        neg_mask = ~pos_mask
        
        # Process positive y values (top half)
        pos_points = points[pos_mask]
        pos_u = u[pos_mask]
        pos_v = v[pos_mask]
        
        # Process negative y values (bottom half)
        neg_points = points[neg_mask]
        neg_u = u[neg_mask]
        neg_v = v[neg_mask] + half_height  # Offset to bottom half
        
        # Ensure valid indices for positive values
        pos_valid = (pos_u >= 0) & (pos_u < img_col) & (pos_v >= 0) & (pos_v < half_height)
        pos_u = pos_u[pos_valid]
        pos_v = pos_v[pos_valid]
        pos_feature = pos_points[pos_valid, 1]
        
        # Ensure valid indices for negative values
        neg_valid = (neg_u >= 0) & (neg_u < img_col) & (neg_v >= half_height) & (neg_v < img_row_aux)
        neg_u = neg_u[neg_valid]
        neg_v = neg_v[neg_valid]
        neg_feature = neg_points[neg_valid, 1]
        
        # Set values for positive features (top half)
        for i in range(len(pos_u)):
            side_map[pos_v[i], pos_u[i]] = max(side_map[pos_v[i], pos_u[i]], pos_feature[i])
            side_mask[pos_v[i], pos_u[i]] = 1
        
        # Set values for negative features (bottom half)
        for i in range(len(neg_u)):
            side_map[neg_v[i], neg_u[i]] = -max(side_map[neg_v[i], neg_u[i]], abs(neg_feature[i]))
            side_mask[neg_v[i], neg_u[i]] = 1
        
        # Remove -inf values
        side_map[side_map == -np.inf] = 0
        
        # **Pad with zeros** to match `img_row`
        padding_size = img_row - img_row_aux
        self.side_map = np.pad(side_map, ((0, padding_size), (0, 0)), mode='constant', constant_values=0)
        self.side_mask = np.pad(side_mask, ((0, padding_size), (0, 0)), mode='constant', constant_values=0)


    def view_map(self, map='bev', outf='outf/', name=None):
        """
        Save TPV perspectives
        
        Parameters:
        - map: (str) Desired map to visualize  ('bev', 'front', or 'side').
        - outf: (str) Output folder
        - name: (str) Image save name
        """

        # Ensure output directory exists
        os.makedirs(outf, exist_ok=True)

        if map == 'bev':
            # Copy map
            bev_map = np.copy(self.input[0])

            # Scale from 0 to 255
            bev_map_normalized = (bev_map * 255).astype(np.uint8)

            # Apply gradient and save
            bev_gradient_map = self.apply_gradient_map(bev_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/bev_map.png'
            cv2.imwrite(filename, bev_gradient_map)

        elif map == 'front':
            # Copy map
            front_map = np.copy(self.input[1])
            
            # Scale from 0 to 255
            front_map_normalized = (front_map * 255).astype(np.uint8)

            # Apply gradient and save
            front_gradient_map = self.apply_gradient_map(front_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/front_map.png'
            cv2.imwrite(filename, front_gradient_map)

        elif map == 'side':
            # Copy map
            side_map = np.copy(self.input[2])
            
            # Scale from 0 to 255
            side_map_normalized = (side_map * 255).astype(np.uint8)
            
            # Apply gradient and save
            side_gradient_map = self.apply_gradient_map(side_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/side_map.png'
            cv2.imwrite(filename, side_gradient_map)


    def view_mask(self, map='bev', outf='outf/'):   
        """
        Save TPV masks

        - 0 values → White
        - 1 values → Blue

        Parameters:
        map : (str) Desired map to visualize ('bev', 'front', or 'side')
        outf : (str) Output folder where the images will be saved
        """

        # Select the correct map
        if map == 'bev':
            mask = np.copy(self.bev_mask)
            filename = f'{outf}bev_mask.png'
        elif map == 'front':
            mask = np.copy(self.front_mask)
            filename = f'{outf}front_mask.png'
        elif map == 'side':
            mask = np.copy(self.side_mask)
            filename = f'{outf}side_mask.png'
        else:
            raise ValueError("Invalid map type. Choose from 'bev', 'front', or 'side'.")

        # Convert mask to 3-channel BGR image
        mask_image = np.ones((*mask.shape, 3), dtype=np.uint8) * 255  # Initialize white background

        # Apply blue color to mask (1 values)
        mask_image[mask == 1] = [255, 0, 0]  # Blue color in BGR

        # Save image
        cv2.imwrite(filename, mask_image)


    def normalize(self):
        """
        Normalize TPV inputs using min-max scaling and update self.input
        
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
                "bev": {"min": H1, "max": H2}, 
                "front": {"min": L1, "max": L2},
                "side": {"min": W1, "max": W2}
        }
    
    
    @staticmethod
    def alias(itr):
        """
        Assigns alias names based on index
        
        """
        alias_map = {0: 'bev', 1: 'front', 2:'side'}
        return alias_map.get(itr, f"feature_{itr}")  # Default to feature_X if unknown