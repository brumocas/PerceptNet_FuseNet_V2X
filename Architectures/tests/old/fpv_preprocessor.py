# -*- coding: utf-8 -*-
# Author: Bruno Costa <up202004966@fe.up.pt>

"""
Convert 3D lidar data to Full-Perspective-View (FPV) representation (Cartesian + Cylindrical)
"""

import numpy as np
import os
import torch
import cv2
from utils.pcd_utils import *
from utils.box_utils import *
from data_utils.pre_processor.base_preprocessor import \
    BasePreprocessor


class FPVPreprocessor(BasePreprocessor):
    def __init__(self, preprocess_params, train):
        super(FPVPreprocessor, self).__init__(preprocess_params, train)
        self.width = self.params['args']['width']
        self.height = self.params['args']['height']
        self.image_size = (self.height, self.width)
        self.lidar_range = self.params['cav_lidar_range']  # Expecting (x_min, x_max, y_min, y_max, z_min, z_max)
        self.order = self.params['order']
        self.normalization_params = None
        self.aux_resol = self.params['aux_resolution']


    def process_pcd_projection(self, pcd_points):
        """
        Creates a Full-Perspective-View (FPV) projection given the PCD
        
        Parameters:
        - pcd_points: (N, 4) array of LiDAR points (x, y, z, intensity)
        
        Updates:
        - self.input: (N, 6) array of FPV projections maps (height_mean_map, height_std_map, front_positive_map, front_negative_map, side_positive_map, side_negative_map)
        - self.input_mask: (N, 6) array of FPV projections masks (height_mean_map, height_std_map, front_positive_map, front_negative_map, side_positive_map, side_negative_map)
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
        self.top_cylindrical_map = np.zeros((self.image_size[0], self.image_size[1]))
        self.top_cylindrical_mask = np.zeros((self.image_size[0], self.image_size[1]))
        self.front_cylindrical_map = np.zeros((self.image_size[0], self.image_size[1]))
        self.front_cylindrical_mask = np.zeros((self.image_size[0], self.image_size[1]))

        # Remove the lidar points of the ego vehicle itself.
        pcd_points = mask_ego_points(pcd_points)
        
        # Project bev view
        self.project_points_to_bev_map(pcd_points)
        
        # Project front view
        self.project_points_to_front_map(pcd_points)

        # Project side view
        self.project_points_to_side_map(pcd_points)

        # Project pcd to cylindrical
        pcd_points_cylindrical = self.xyz_to_cylindrical(pcd_points)

        # Get cylindrical views
        self.project_points_to_front_cylindrical_map(pcd_points_cylindrical)
        self.project_points_to_top_cylindrical_map(pcd_points_cylindrical)

        # Create an input to store the TPV projected data
        self.input = np.array([self.bev_map, self.front_map, self.side_map, self.top_cylindrical_map, self.front_cylindrical_map])
        self.input_mask = np.array([self.bev_mask, self.front_mask, self.side_mask, self.top_cylindrical_mask, self.front_cylindrical_mask])

        # Normalize input data
        self.normalize()

        # Return dict with data
        return {
            "input": self.input
        }
   

    def xyz_to_cylindrical(self, points):
        """
        Cartesian to cylindrical coordinates
        
        Parameters:
        - pcd_points: (N, 4) array of LiDAR points in cartesian coordiantes (x, y, z, intensity)
        
        Returns:
        - cylindrical: (N, 3) array of LiDAR points in cylindrical coordiantes (r, theta, z)
        """
        # Ensure input is a numpy array
        points = np.asarray(points)
        
        # Extract x, y, z components
        x = points[:, 0]
        y = points[:, 1]
        z = points[:, 2]
        
        # Calculate r (radial distance from z-axis)
        r = np.sqrt(x**2 + y**2)
        
        # Calculate theta (azimuthal angle in radians)
        # Using arctan2 to get the angle in the correct quadrant [-π, π]
        theta = np.arctan2(y, x)
        
        # Combine into cylindrical coordinates [r, theta, z]
        cylindrical = np.column_stack((r, theta, z))
        
        return cylindrical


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

        feature = filtered_points[:, 0]  # Extract distance values for the filtered points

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

        feature = filtered_points[:, 1]  # Extract distance values for the filtered points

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


    def project_points_to_front_cylindrical_map(self, pcd_points, angle_shift=0.0):
        """
        Create a FRONT (theta, z) cylindrical projection given the PCD with angle shift
        
        Parameters:
        - pcd_points: (N, 3) array of cylindrical points (r, theta, z)
        - angle_shift: angle in radians to shift the projection (default: 0.0)
        
        Updates:
        - self.front_cylindrical_map: (w, h) array with the FRONT cylindrical map projection
        - self.front_cylindrical_mask: (w, h) array with the FRONT cylindrical mask projection
        """
        L1, W1, H1, L2, W2, H2 = self.lidar_range
        
        img_row, img_col = self.image_size
        img_row_aux = self.aux_resol  # Temporary reduced row size
        
        # Create an empty front map initialized to -inf
        front_map = np.full((img_row_aux, img_col), -np.inf)
        front_mask = np.zeros((img_row_aux, img_col), dtype=bool)
        
        # Apply angle shift to theta values
        shifted_points = pcd_points.copy()
        shifted_points[:, 1] = (shifted_points[:, 1] + angle_shift) % (2 * np.pi)
        
        # Remap the shifted angles from [0, 2π] to [-π, π] for consistent processing
        mask_remap = shifted_points[:, 1] > np.pi
        shifted_points[mask_remap, 1] -= 2 * np.pi
        
        # Define range parameters for cylindrical coordinates
        theta_min, theta_max = -np.pi, np.pi  # Full 360° view
        z_min, z_max = H1, H2  # Height range
        
        # Define scaling factors
        theta_range = theta_max - theta_min
        z_range = z_max - z_min
        scale_theta = img_col / theta_range
        scale_z = img_row_aux / z_range
        
        # Compute front-view coordinates in cylindrical space
        # theta is mapped to columns (u)
        # z is mapped to rows (v)
        u = ((shifted_points[:, 1] - theta_min) * scale_theta).astype(int)
        v = ((shifted_points[:, 2] - z_min) * scale_z).astype(int)
        
        # Flip z-axis to align with image coordinates (origin at top-left)
        v = img_row_aux - v - 1
        
        # Ensure valid indices (within the map)
        mask = (u >= 0) & (u < img_col) & (v >= 0) & (v < img_row_aux)
        
        # Apply the mask to filter points and extract relevant features
        filtered_points = pcd_points[mask]  # Use original r values from pcd_points
        r = filtered_points[:, 0]  # Radial distance
        u = u[mask]
        v = v[mask]
        
        # Use radial distance as the feature
        feature = r
        
        # Set feature values for the front cylindrical map
        # For overlapping points, keep the closest one (minimum radial distance)
        for i in range(len(u)):
            if not front_mask[v[i], u[i]] or feature[i] < front_map[v[i], u[i]]:
                front_map[v[i], u[i]] = feature[i]
                front_mask[v[i], u[i]] = True
        
        # Remove -inf values
        front_map[front_map == -np.inf] = 0
        
        # Pad with zeros to match img_row if needed
        if img_row_aux != img_row:
            padding_size = img_row - img_row_aux
            padded_front_map = np.pad(front_map, ((0, padding_size), (0, 0)), mode='constant', constant_values=0)
            padded_front_mask = np.pad(front_mask, ((0, padding_size), (0, 0)), mode='constant', constant_values=0)
        else:
            padded_front_map = front_map
            padded_front_mask = front_mask
        
        # Update class attributes
        self.front_cylindrical_map = padded_front_map
        self.front_cylindrical_mask = np.zeros((img_row, img_col), dtype=bool)
        
        # Copy valid points to the mask
        for i in range(len(u)):
            if v[i] < img_row_aux and u[i] < img_col:
                self.front_cylindrical_mask[v[i], u[i]] = True
                
        return self.front_cylindrical_map, self.front_cylindrical_mask
    

    def project_points_to_top_cylindrical_map(self, pcd_points, angle_shift=0.0):
        """
        Create TOP (theta, r) a cylindrical  view projection (r-theta plane)
        
        Parameters:
        - pcd_points: (N, 3) array of cylindrical points (r, theta, z)
        - angle_shift: angle in radians to shift the projection (default: 0.0)
        
        Updates:
        - self.top_cylindrical_map: (w, h) array with the TOP cylindrical map projection
        - self.top_cylindrical_mask: (w, h) array with the TOP cylindrical mask projection
        
        Returns:
        - Tuple of (top_cylindrical_map, top_cylindrical_mask)
        """
        img_row, img_col = self.image_size
        
        # Create empty map and mask
        top_map = np.full((img_row, img_col), -np.inf)
        top_mask = np.zeros((img_row, img_col), dtype=bool)
        
        # Apply angle shift to theta values if needed
        shifted_points = pcd_points.copy()
        shifted_points[:, 1] = (shifted_points[:, 1] + angle_shift) % (2 * np.pi)
        
        # Remap the shifted angles from [0, 2π] to [-π, π] for consistent processing
        mask_remap = shifted_points[:, 1] > np.pi
        shifted_points[mask_remap, 1] -= 2 * np.pi
        
        # Define coordinate system for the top view
        # We'll use polar coordinates where:
        # - Radius (r) will map to the vertical axis (v) - from center to edge
        # - Theta (θ) will map to the horizontal axis (u) - around the circle
        
        # Get max radius for scaling
        # TODO: Given by the Lidar max range
        max_radius = 120
        
        # Define range parameters
        theta_min, theta_max = -np.pi, np.pi  # Full 360° view
        r_min, r_max = 0, max_radius  # Radius range
        
        # Define scaling factors
        theta_range = theta_max - theta_min
        r_range = r_max - r_min
        scale_theta = img_col / theta_range
        scale_r = img_row / r_range
        
        # Compute top-view coordinates
        # theta is mapped to columns (u)
        # r is mapped to rows (v)
        u = ((shifted_points[:, 1] - theta_min) * scale_theta).astype(int)
        v = ((shifted_points[:, 0] - r_min) * scale_r).astype(int)
        
        # Flip r-axis so that 0 is at the center and max is at the edge
        v = img_row - v - 1
        
        # Ensure valid indices (within the map)
        mask = (u >= 0) & (u < img_col) & (v >= 0) & (v < img_row)
        
        # Apply the mask to filter points and extract relevant features
        filtered_points = pcd_points[mask]
        z = filtered_points[:, 2]  # Height (z) will be our feature
        u = u[mask]
        v = v[mask]
        
        # Set feature values for the top cylindrical map
        # Use height as the feature value
        for i in range(len(u)):
            # Keep the highest point for overlapping pixels
            # (or you could use other strategies like closest to ground or average)
            if not top_mask[v[i], u[i]] or z[i] > top_map[v[i], u[i]]:
                top_map[v[i], u[i]] = z[i]
                top_mask[v[i], u[i]] = True
        
        # Remove -inf values
        top_map[top_map == -np.inf] = 0
        
        # Store as class attributes
        self.top_cylindrical_map = top_map
        self.top_cylindrical_mask = top_mask


    def view_map(self, map='bev', outf='outf/', name=None):
        """
        Save FPV map perspectives
        
        Parameters:
        - map: (str) Desired map to visualize  ('bev', 'front', 'front_c', 'top_c' or 'side').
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

        elif map == 'front_c':
            # Copy map
            front_cylindrical_map = np.copy(self.input[4])
            
            # Scale from 0 to 255
            front_cylindrical_map_normalized = (front_cylindrical_map * 255).astype(np.uint8)
            
            # Apply gradient and save
            front_cylindrical_gradient_map = self.apply_gradient_map(front_cylindrical_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/front_cylindrical_map.png'
            cv2.imwrite(filename, front_cylindrical_gradient_map)

        elif map == 'top_c':
            # Copy map
            top_cylindrical_map = np.copy(self.input[3])
            
            # Scale from 0 to 255
            top_cylindrical_map_normalized = (top_cylindrical_map * 255).astype(np.uint8)
            
            # Apply gradient and save
            top_cylindrical_gradient_map = self.apply_gradient_map(top_cylindrical_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/top_cylindrical_map.png'
            cv2.imwrite(filename, top_cylindrical_gradient_map)


    def view_mask(self, map='bev', outf='outf/'):   
        """
        Save FPV masks perspectives

        - 0 values → White
        - 1 values → Blue

        Parameters:
        map : (str) Desired map to visualize ('bev', 'front', 'front_c', 'top_c' or 'side')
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
        elif map == 'front_c':
            mask = np.copy(self.front_cylindrical_mask)
            filename = f'{outf}front_cylindrical_mask.png'
        elif map == 'top_c':
            mask = np.copy(self.top_cylindrical_mask)
            filename = f'{outf}top_cylindrical_mask.png'
        else:
            raise ValueError("Invalid map type. Choose from 'bev', 'front', 'front_c' or 'side'.")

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
                "front": {"min": W1, "max": W2},
                "side": {"min": L1, "max": L2},
                "height": {"min": H1, "max": H2}, 
                "range": {"min": 0.0, "max": 120}
        }
    

    @staticmethod
    def alias(itr):
        """
        Assigns alias names based on index
        
        """
        alias_map = {0:'bev', 1:'front', 2:'side', 3:'height', 4:'range'}
        return alias_map.get(itr, f"feature_{itr}")  # Default to feature_X if unknown