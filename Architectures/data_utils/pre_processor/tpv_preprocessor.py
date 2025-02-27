# -*- coding: utf-8 -*-
# Author: Bruno Costa <up202004966@fe.up.pt>

"""
Convert 3D lidar data to TPV 
"""

import numpy as np
import torch
import cv2
from utils.pcd_utils import *
from utils.box_utils import *
from data_utils.pre_processor.base_preprocessor import \
    BasePreprocessor

# Class to compute TPV projection
class TPVPreprocessor(BasePreprocessor):
    def __init__(self, preprocess_params, train):
        super(TPVPreprocessor, self).__init__(preprocess_params, train)
        self.width = self.params['args']['width']
        self.height = self.params['args']['height']
        self.image_size = (self.height, self.width)
        self.lidar_range = self.params['cav_lidar_range']  # Expecting (x_min, x_max, y_min, y_max, z_min, z_max)
        self.order = self.params['order']
        self.feature_params = self.params['feature']
        self.bev_mask = np.zeros((self.image_size[0], self.image_size[1]))
        self.bev_map = np.zeros((self.image_size[0], self.image_size[1]))
        self.front_mask = np.zeros((self.image_size[0], self.image_size[1]))
        self.front_map = np.zeros((self.image_size[0], self.image_size[1]))
        self.side_mask = np.zeros((self.image_size[0], self.image_size[1]))
        self.side_map = np.zeros((self.image_size[0], self.image_size[1]))
        self.input = None
        self.normalization_params = None


    def process_pcd_projection(self, pcd_points):
        "Project standard cartesian TPV projection"

        # Remove the lidar points of the ego vehicle itself.
        pcd_points = mask_ego_points(pcd_points)
        
        # Project bev view
        self.project_points_to_bev_map(pcd_points)
        
        # Project front view
        self.project_points_to_front_map(pcd_points)

        # Project side view
        self.project_points_to_side_map(pcd_points)

        # Create an input to store the data
        self.input = np.array([self.bev_map, self.front_map, self.side_map])

        # Normalize data
        self.normalize()

        # Return dict with data
        return {
            "input": self.input
        }


    def project_points_to_bev_map(self, points):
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

        # Select feature based on 'feature_param'
        if self.feature_params == 'distance':
            # Calculate Euclidean distance from the LIDAR origin (L1, W1, H1) if distance is desired
            feature = filtered_points[:, 2]
        elif self.feature_params == 'intensity':
            feature = filtered_points[:, 3]  # Extract intensity values for the filtered points
        else:
            raise ValueError("Invalid feature_param. Use 'distance' or 'intensity'.")

        # Set feature values for the BEV map (Max intensity or distance of the point to the projection)
        for i in range(len(u)):
            bev_map[v[i], u[i]] = max(bev_map[v[i], u[i]], feature[i])  # Use max feature if overlap occurs

        # Remove -inf values
        bev_map[bev_map == -np.inf] = 0

        # Update values
        self.bev_mask[v, u] = 1
        self.bev_map = bev_map


    def project_points_to_front_map(self, points,):
        L1, W1, H1, L2, W2, H2 = self.lidar_range
        img_row, img_col = self.image_size

        # Define scaling factors
        range_x = L2 - L1
        range_z = H2 - H1
        scale_x = img_col / range_x
        scale_z = img_row / range_z
        #scale_x = 4
        #scale_z = 30

        # Create an empty front map initialized to -inf
        front_map = np.full((img_row, img_col), -np.inf)

        #points = points[points[:, 1] > 0]

        # Compute front-view coordinates
        u = ((points[:, 0] - L1) * scale_x).astype(int)
        v = ((points[:, 2] - H1) * scale_z).astype(int)

        # Flip y-axis to align with image coordinates
        v = img_row - v

        # Ensure valid indices (within the map)
        mask = (u >= 0) & (u < img_col) & (v >= 0) & (v < img_row)

        # Apply the mask to filter points and extract intensity
        filtered_points = points[mask]
        u = u[mask]
        v = v[mask]

        if self.feature_params=='distance':
            feature = filtered_points[:, 1]  # Extract distance values for the filtered points
        elif self.feature_params=='intensity':
            feature = filtered_points[:, 3]  # Extract intensity values for the filtered points

        # Set intensity values for the front map (Max intensity or distance of the point to the projection)
        for i in range(len(u)):
            front_map[v[i], u[i]] = max(front_map[v[i], u[i]], feature[i])  # Use max feature if overlap occurs
        
        # Remove -inf values
        front_map[front_map == -np.inf] = 0

        # Update values
        self.front_mask[v, u] = 1
        self.front_map = front_map

   
    def project_points_to_side_map(self, points):
        L1, W1, H1, L2, W2, H2 = self.lidar_range
        img_row, img_col = self.image_size

        # Define scaling factors
        range_y = W2 - W1
        range_z = H2 - H1
        scale_y = img_col / range_y
        scale_z = img_row / range_z
        #scale_y = 10
        #scale_z = 40

        # Create an empty front map initialized to -inf
        side_map = np.full((img_row, img_col), -np.inf)

        #points = points[points[:, 0] > 0]

        # Compute side-view coordinates
        u = ((points[:, 1] - W1) * scale_y).astype(int)
        v = ((points[:, 2] - H1) * scale_z).astype(int)

        # Flip y-axis to align with image coordinates
        v = img_row - v

        # Ensure valid indices (within the map)
        mask = (u >= 0) & (u < img_col) & (v >= 0) & (v < img_row)

        # Apply the mask to filter points and extract intensity
        filtered_points = points[mask]
        u = u[mask]
        v = v[mask]
        
        if self.feature_params=='distance':
            feature = filtered_points[:, 0]  # Extract distance values for the filtered points
        elif self.feature_params=='intensity':
            feature = filtered_points[:, 3]  # Extract intensity values for the filtered points

        # Set intensity values for the side map (Max intensity or intensity of the point)
        for i in range(len(u)):
            side_map[v[i], u[i]] = max(side_map[v[i], u[i]], feature[i])  # Use max feature if overlap occurs

        # Remove -inf values
        side_map[side_map == -np.inf] = 0

        # Update values
        self.side_mask[v, u] = 1
        self.side_map = side_map


    def view_map(self, map='bev', outf='outf/'):
        L1, W1, H1, L2, W2, H2 = self.lidar_range

        if map=='bev':
            # Copy map
            bev_map = np.copy(self.bev_map)

            # Adjust according to feature parameter
            if self.feature_params == 'distance':
                bev_map[bev_map == 0] = H1
            elif self.feature_params == 'intensity':
                bev_map[bev_map == 0] = np.min(bev_map)

            # Normalize data for better visualization
            min_val = np.min(bev_map)
            max_val = np.max(bev_map)
            bev_map_normalized = ((bev_map - min_val)/(max_val - min_val) * 255).astype(np.uint8)

            # Apply gradient
            bev_gradient_map = self.apply_gradient_map(bev_map_normalized)

            # Save gradient
            cv2.imwrite(f'{outf}bev_map.png', bev_gradient_map)
        
        elif map=='front':
            # Copy map
            front_map = np.copy(self.front_map)

            # Adjust according to feature parameter
            if self.feature_params == 'distance':
                front_map[front_map == 0] = W1
            elif self.feature_params == 'intensity':
                front_map[front_map == 0] = np.min(front_map)
            
           
            # Normalize data for better visualization
            min_val = np.min(front_map)
            max_val = np.max(front_map)
            front_map_normalized = ((front_map - min_val)/(max_val - min_val) * 255).astype(np.uint8)
            
            # Apply gradient
            front_gradient_map = self.apply_gradient_map(front_map_normalized)
            
            # Save gradient
            cv2.imwrite(f'{outf}front_map.png', front_gradient_map)

        elif map=='side':
            # Copy map
            side_map = np.copy(self.side_map)

            # Adjust according to feature parameter
            if self.feature_params == 'distance':
                side_map[side_map == 0] = L1
            elif self.feature_params == 'intensity':
                side_map[side_map == 0] = np.min(side_map)
            
            # Normalize data for better visualization
            min_val = np.min(side_map)
            max_val = np.max(side_map)
            side_map_normalized = ((side_map - min_val)/(max_val - min_val) * 255).astype(np.uint8)
            
            # Apply gradient
            side_gradient_map = self.apply_gradient_map(side_map_normalized)
            
            # Save gradient
            cv2.imwrite(f'{outf}side_map.png', side_gradient_map)
        
        else:
            raise ValueError("Invalid map type. Choose from 'bev', 'front', or 'side'.")


    def view_mask(self, map='bev', outf='outf/'):   
        """
        Visualizes and saves the binary mask as an image.

        - 0 values → White
        - 1 values → Blue

        Parameters
        ----------
        map : str
            The type of map to visualize ('bev', 'front', or 'side').
        outf : str
            The output folder where the images will be saved.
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
       

    @staticmethod
    def apply_gradient_map(map_data):
        """
        Create a colormap for gradient (using OpenCV's COLORMAP_JET which gives a blue to red gradient)
        """

        # Ensure the map is in the range [0, 255]
        map_normalized = np.clip(map_data, 0, 255).astype(np.uint8)
        
        # Apply the gradient using OpenCV's COLORMAP_JET
        # The 'JET' colormap ranges from blue (low values) to red (high values)
        gradient_map = cv2.applyColorMap(map_normalized, cv2.COLORMAP_JET)

        return gradient_map
    

    def normalize(self):
        """Normalize TPV inputs using min-max scaling and update self.input."""

        if self.normalization_params is None:
            self.normalization_params = self.get_normalization_params()

        for i, data in enumerate(self.input):
            alias = self.alias(i)

            if alias not in self.normalization_params[self.feature_params]:
                raise KeyError(f"Missing normalization parameters for {alias}")
            
            # Get min and max param values
            min_val = self.normalization_params[self.feature_params][alias]["min"]  # Scalar min
            max_val = self.normalization_params[self.feature_params][alias]["max"]  # Scalar max

            # Min-Max Scaling (Updating `self.input` directly)
            self.input[i] = np.clip((data - min_val) / (max_val - min_val + 1e-8), 0, 1)

         
    def get_normalization_params(self):
        """Compute min and max normalization parameters"""

        # TODO: Hardcoded values - Should be computed dynamically for your dataset

        L1, W1, H1, L2, W2, H2 = self.params["cav_lidar_range"]

        return {
            "distance": {  # Normalization params for distance
                "bev": {"min": H1, "max": H2}, 
                "front": {"min": W1, "max": W2},
                "side": {"min": L1, "max": L2}
            },
            "intensity": {  # Normalization params for intensity
                "bev": {"min": 0.6196, "max": 0.9922}, 
                "front": {"min": 0.6196, "max": 0.9922},
                "side": {"min": 0.6196, "max": 0.9922}
            }
        }
    
    @staticmethod
    def alias(itr):
        """Assigns alias names based on index"""
        alias_map = {0: 'bev', 1: 'front', 2:'side'}
        return alias_map.get(itr, f"feature_{itr}")  # Default to feature_X if unknown


