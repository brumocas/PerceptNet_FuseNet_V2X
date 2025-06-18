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
from collections import deque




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
        try:
            self.voxelize = self.params['voxelize']
        except:
            self.voxelize = False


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
        self.height_max_map = np.zeros((self.image_size[0], self.image_size[1]))
        self.height_std_map = np.zeros((self.image_size[0], self.image_size[1]))
        self.front_positive_map = np.zeros((self.image_size[0], self.image_size[1]))
        self.front_negative_map = np.zeros((self.image_size[0], self.image_size[1]))
        self.side_positive_map = np.zeros((self.image_size[0], self.image_size[1]))
        self.side_negative_map = np.zeros((self.image_size[0], self.image_size[1]))
        self.height_max_mask = np.zeros((self.image_size[0], self.image_size[1]))
        self.height_std_mask = np.zeros((self.image_size[0], self.image_size[1]))
        self.front_positive_mask = np.zeros((self.image_size[0], self.image_size[1]))
        self.front_negative_mask = np.zeros((self.image_size[0], self.image_size[1]))
        self.side_positive_mask = np.zeros((self.image_size[0], self.image_size[1]))
        self.side_negative_mask = np.zeros((self.image_size[0], self.image_size[1]))

        # Remove the lidar points of the ego vehicle itself.
        pcd_points = mask_ego_points(pcd_points)
        
        # Project bev view (height and std)
        self.project_points_to_bev_map(pcd_points)
        
        # Voxelize
        if self.voxelize:
            # 3D PCD to Voxels
            voxels =  self.point_cloud_to_voxels(pcd_points, voxel_size=0.2)
            
            # Project front view (positive and negative)
            self.project_voxels_to_front_map(voxels, voxel_size=0.2)

            # Project side view (positive and negative)
            self.project_voxels_to_side_map(pcd_points, voxel_size=0.2)
            
        else:
            # Project front view (positive and negative)
            self.project_points_to_front_map(pcd_points)

            # Project side view (positive and negative)
            self.project_points_to_side_map(pcd_points)
        
        # Create an input to store the TPV projected data
        self.input = np.array([self.height_max_map, self.height_std_map, self.front_positive_map, self.front_negative_map, self.side_positive_map, self.side_negative_map])
        self.input_mask = np.array([self.height_max_mask, self.height_std_mask, self.front_positive_mask, self.front_negative_mask, self.side_positive_mask, self.side_negative_mask])

        # Normalize input data
        self.normalize()

        # Return dict with data
        return {
            "input": self.input
        }
    
    
    def point_cloud_to_voxels(self, points, voxel_size, origin=None):
        """
        Converts point cloud to voxel centers.

        Returns:
            voxel_centers: (N, 3) array of voxel center coordinates.
        """
        assert points.shape[1] >= 3, "Input must be Nx3 or Nx4 point cloud"
        
        if origin is None:
            origin = np.min(points[:, :3], axis=0)
        
        # Compute voxel indices
        voxel_indices = np.floor((points[:, :3] - origin) / voxel_size).astype(int)
        voxel_indices = np.unique(voxel_indices, axis=0)

        # Convert indices to voxel center coordinates
        voxel_centers = origin + (voxel_indices + 0.5) * voxel_size

        return voxel_centers
    

    def project_voxels_to_front_map(self, voxel_centers, voxel_size):
        """
        Project voxel blocks (not cjust centers) onto a front-view (y-z) plane.

        Parameters:
        - voxel_centers: (N, 3) array of voxel (x, y, z) centers
        - voxel_size: float, size of voxel in meters (assumes cube voxels)

        Updates:
        - self.front_positive_map, self.front_negative_map
        - self.front_positive_mask, self.front_negative_mask
        """
        L1, W1, H1, L2, W2, H2 = self.lidar_range
        img_row, img_col = self.image_size
        img_row_aux = self.aux_resol

        # Cut the PCD to maintain aspect ratio
        W1 = -25
        W2 = 25

        # Filter voxels in range
        in_bounds = (
            (voxel_centers[:, 0] >= L1) & (voxel_centers[:, 0] <= L2) &
            (voxel_centers[:, 1] >= W1) & (voxel_centers[:, 1] <= W2) &
            (voxel_centers[:, 2] >= H1) & (voxel_centers[:, 2] <= H2)
        )
        voxel_centers = voxel_centers[in_bounds]

        # Compute scale (pixel per meter)
        scale_y = img_col / (W2 - W1)
        scale_z = img_row_aux / (H2 - H1)

        # Initialize maps
        front_positive_map = np.full((img_row_aux, img_col), np.inf)
        front_negative_map = np.full((img_row_aux, img_col), -np.inf)
        front_positive_mask = np.zeros((img_row_aux, img_col), dtype=np.uint8)
        front_negative_mask = np.zeros((img_row_aux, img_col), dtype=np.uint8)

        def draw_voxels(points, is_positive):
            for point in points:
                x, y, z = point

                # Determine voxel boundaries in pixel space
                y_min = int((y - voxel_size / 2 - W1) * scale_y)
                y_max = int((y + voxel_size / 2 - W1) * scale_y)
                z_min = int((z - voxel_size / 2 - H1) * scale_z)
                z_max = int((z + voxel_size / 2 - H1) * scale_z)

                # Flip vertically
                z_min_img = img_row_aux - z_max
                z_max_img = img_row_aux - z_min

                # Clamp to image bounds
                y_min = max(0, y_min)
                y_max = min(img_col, y_max)
                z_min_img = max(0, z_min_img)
                z_max_img = min(img_row_aux, z_max_img)

                # Fill pixels
                if is_positive:
                    for v in range(z_min_img, z_max_img):
                        for u in range(y_min, y_max):
                            if x < front_positive_map[v, u]:
                                front_positive_map[v, u] = x
                                front_positive_mask[v, u] = 1
                else:
                    for v in range(z_min_img, z_max_img):
                        for u in range(y_min, y_max):
                            if x > front_negative_map[v, u]:
                                front_negative_map[v, u] = -x
                                front_negative_mask[v, u] = 1

        pos_voxels = voxel_centers[voxel_centers[:, 0] > 0]
        neg_voxels = voxel_centers[voxel_centers[:, 0] < 0]

        if len(pos_voxels) > 0:
            draw_voxels(pos_voxels, is_positive=True)
        if len(neg_voxels) > 0:
            draw_voxels(neg_voxels, is_positive=False)

        # Replace infinities with 0
        front_positive_map[front_positive_map == np.inf] = 0
        front_negative_map[front_negative_map == -np.inf] = 0

        # Center pad to full height
        pad = img_row - img_row_aux
        pad_before = pad // 2
        pad_after = pad - pad_before

        self.front_positive_map = np.pad(front_positive_map, ((pad_before, pad_after), (0, 0)), mode='constant')
        self.front_negative_map = np.pad(front_negative_map, ((pad_before, pad_after), (0, 0)), mode='constant')
        self.front_positive_mask = np.pad(front_positive_mask, ((pad_before, pad_after), (0, 0)), mode='constant')
        self.front_negative_mask = np.pad(front_negative_mask, ((pad_before, pad_after), (0, 0)), mode='constant')


    def project_points_to_side_map(self, points, voxel_size):
            """
            Create a SIDE (x, z) projection with voxel-size pixel coverage.

            Parameters:
            - points: (N, 4) array of LiDAR points (x, y, z, intensity)
            - voxel_size: size of voxel in meters

            Updates:
            - self.side_positive_map, self.side_negative_map
            - self.side_positive_mask, self.side_negative_mask
            """

            L1, W1, H1, L2, W2, H2 = self.lidar_range
            img_row, img_col = self.image_size
            img_row_aux = self.aux_resol

            # Cut to fixed forward range
            L1 = -25
            L2 = 25
            points = mask_points_by_range(points, [L1, W1, H1, L2, W2, H2])

            # Scale from meters to pixels
            scale_x = img_col / (L2 - L1)
            scale_z = img_row_aux / (H2 - H1)

            # Map initialization
            side_positive_map = np.full((img_row_aux, img_col), np.inf)
            side_negative_map = np.full((img_row_aux, img_col), -np.inf)
            side_positive_mask = np.zeros((img_row_aux, img_col), dtype=np.uint8)
            side_negative_mask = np.zeros((img_row_aux, img_col), dtype=np.uint8)

            def draw_voxel_box(x, y, z, is_positive):
                # Determine pixel range covered by voxel
                u_min = int((x - voxel_size / 2 - L1) * scale_x)
                u_max = int((x + voxel_size / 2 - L1) * scale_x)
                v_min = int((z - voxel_size / 2 - H1) * scale_z)
                v_max = int((z + voxel_size / 2 - H1) * scale_z)

                # Flip vertically (z direction)
                v_min_img = img_row_aux - v_max
                v_max_img = img_row_aux - v_min

                # Clamp to image bounds
                u_min = max(0, u_min)
                u_max = min(img_col, u_max)
                v_min_img = max(0, v_min_img)
                v_max_img = min(img_row_aux, v_max_img)

                for v in range(v_min_img, v_max_img):
                    for u in range(u_min, u_max):
                        if is_positive:
                            if y < side_positive_map[v, u]:
                                side_positive_map[v, u] = y
                                side_positive_mask[v, u] = 1
                        else:
                            if y > side_negative_map[v, u]:
                                side_negative_map[v, u] = -y
                                side_negative_mask[v, u] = 1

            for point in points:
                x, y, z, _ = point
                if y > 0:
                    draw_voxel_box(x, y, z, is_positive=True)
                elif y < 0:
                    draw_voxel_box(x, y, z, is_positive=False)

            # Fill invalid values
            side_positive_map[side_positive_map == np.inf] = 0
            side_negative_map[side_negative_map == -np.inf] = 0

            # Center pad to full row size
            pad_total = img_row - img_row_aux
            pad_top = pad_total // 2
            pad_bottom = pad_total - pad_top

            self.side_positive_map = np.pad(side_positive_map, ((pad_top, pad_bottom), (0, 0)), mode='constant')
            self.side_negative_map = np.pad(side_negative_map, ((pad_top, pad_bottom), (0, 0)), mode='constant')
            self.side_positive_mask = np.pad(side_positive_mask, ((pad_top, pad_bottom), (0, 0)), mode='constant')
            self.side_negative_mask = np.pad(side_negative_mask, ((pad_top, pad_bottom), (0, 0)), mode='constant')


    def project_points_to_bev_map(self, points):
        """
        Create a BEV projection given the PCD using only the height feature
        with three different statistical measures
        
        Parameters:
        - points: (N, 4) array of LiDAR points (x, y, z, intensity)
        
        Updates:
        - self.height_max_map: (w, h) array with the BEV map projection using height max as feature
        - self.height_std_map: (w, h) array with the BEV map projection using height std as feature
        - self.height_max_mask: (w, h) array with the BEV map projection using height max as feature
        - self.height_std_mask: (w, h) array with the BEV map projection using height std as feature
        
        Returns:
        - height_max_mask: (w, h) array with the BEV map projection mask for height max
        - height_std_mask: (w, h) array with the BEV map projection mask for height std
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
            
            # Collect all height values per cell and std calculations
            if cell not in height_values:
                height_values[cell] = []
            height_values[cell].append(height_feature[i])
            
            # Mark cell as occupied
            self.height_max_mask[cell] = 1
            self.height_std_mask[cell] = 1
        
        # Initialize std maps with zeros
        height_std_map = np.zeros((img_row, img_col))
        
        # Compute std for each cell
        for cell, values in height_values.items():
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
        self.height_std_map = height_std_map
        

    def project_voxels_to_side_map(self, points, voxel_size):
        """
        Create a SIDE (x, z) projection with voxel-size pixel coverage.

        Parameters:
        - points: (N, 4) array of LiDAR points (x, y, z, intensity)
        - voxel_size: size of voxel in meters

        Updates:
        - self.side_positive_map, self.side_negative_map
        - self.side_positive_mask, self.side_negative_mask
        """

        L1, W1, H1, L2, W2, H2 = self.lidar_range
        img_row, img_col = self.image_size
        img_row_aux = self.aux_resol

        # Cut to fixed forward range
        L1 = -25
        L2 = 25
        points = mask_points_by_range(points, [L1, W1, H1, L2, W2, H2])

        # Scale from meters to pixels
        scale_x = img_col / (L2 - L1)
        scale_z = img_row_aux / (H2 - H1)

        # Map initialization
        side_positive_map = np.full((img_row_aux, img_col), np.inf)
        side_negative_map = np.full((img_row_aux, img_col), -np.inf)
        side_positive_mask = np.zeros((img_row_aux, img_col), dtype=np.uint8)
        side_negative_mask = np.zeros((img_row_aux, img_col), dtype=np.uint8)

        def draw_voxel_box(x, y, z, is_positive):
            # Determine pixel range covered by voxel
            u_min = int((x - voxel_size / 2 - L1) * scale_x)
            u_max = int((x + voxel_size / 2 - L1) * scale_x)
            v_min = int((z - voxel_size / 2 - H1) * scale_z)
            v_max = int((z + voxel_size / 2 - H1) * scale_z)

            # Flip vertically (z direction)
            v_min_img = img_row_aux - v_max
            v_max_img = img_row_aux - v_min

            # Clamp to image bounds
            u_min = max(0, u_min)
            u_max = min(img_col, u_max)
            v_min_img = max(0, v_min_img)
            v_max_img = min(img_row_aux, v_max_img)

            for v in range(v_min_img, v_max_img):
                for u in range(u_min, u_max):
                    if is_positive:
                        if y < side_positive_map[v, u]:
                            side_positive_map[v, u] = y
                            side_positive_mask[v, u] = 1
                    else:
                        if y > side_negative_map[v, u]:
                            side_negative_map[v, u] = -y
                            side_negative_mask[v, u] = 1

        for point in points:
            x, y, z, _ = point
            if y > 0:
                draw_voxel_box(x, y, z, is_positive=True)
            elif y < 0:
                draw_voxel_box(x, y, z, is_positive=False)

        # Fill invalid values
        side_positive_map[side_positive_map == np.inf] = 0
        side_negative_map[side_negative_map == -np.inf] = 0

        # Center pad to full row size
        pad_total = img_row - img_row_aux
        pad_top = pad_total // 2
        pad_bottom = pad_total - pad_top

        self.side_positive_map = np.pad(side_positive_map, ((pad_top, pad_bottom), (0, 0)), mode='constant')
        self.side_negative_map = np.pad(side_negative_map, ((pad_top, pad_bottom), (0, 0)), mode='constant')
        self.side_positive_mask = np.pad(side_positive_mask, ((pad_top, pad_bottom), (0, 0)), mode='constant')
        self.side_negative_mask = np.pad(side_negative_mask, ((pad_top, pad_bottom), (0, 0)), mode='constant')


    def project_points_to_front_map(self, points):
        """
        Create a FRONT (y, z) projection given the PCD 
        
        Parameters:
        - points: (N, 4) array of LiDAR points (x, y, z, intensity)
        
        Updates:
        - self.front_positive_map: (w, h) array with the FRONT map projection where x > 0
        - self.front_positive_mask: (w, h) array with the FRONT mask projection where x > 0
        - self.front_negative_map: (w, h) array with the FRONT map projection where x < 0
        - self.front_negative_mask: (w, h) array with the FRONT mask projection where x < 0
        """
        
        L1, W1, H1, L2, W2, H2 = self.lidar_range
        img_row, img_col = self.image_size
        img_row_aux = self.aux_resol  # Temporary reduced row size

        # Cut the PCD to maintain aspect ratio
        W1 = -25
        W2 = 25
        mask_range = [L1, W1, H1, L2, W2, H2]
        points = mask_points_by_range(points, mask_range)
        
        # Define scaling factors
        range_y = W2 - W1
        range_z = H2 - H1
        scale_y = img_col / range_y
        scale_z = img_row_aux / range_z  # Use img_row_aux instead of img_row
        
        # Create empty front maps initialized for min/max operations
        front_positive_map = np.full((img_row_aux, img_col), np.inf)  # For positive x, we want minimum (closest to origin)
        front_negative_map = np.full((img_row_aux, img_col), -np.inf)  # For negative x, we want maximum (closest to origin)
        
        # Create empty masks for positive and negative x
        front_positive_mask = np.zeros((img_row_aux, img_col), dtype=np.uint8)
        front_negative_mask = np.zeros((img_row_aux, img_col), dtype=np.uint8)
        
        # Split points based on x value
        positive_x_points = points[points[:, 0] > 0]
        negative_x_points = points[points[:, 0] < 0]
        
        # Process positive x points
        if len(positive_x_points) > 0:
            # Compute front-view coordinates
            u_pos = ((positive_x_points[:, 1] - W1) * scale_y).astype(int)
            v_pos = ((positive_x_points[:, 2] - H1) * scale_z).astype(int)
            
            # Flip y-axis to align with image coordinates
            v_pos = img_row_aux - v_pos
            
            # Ensure valid indices (within the map)
            mask_pos = (u_pos >= 0) & (u_pos < img_col) & (v_pos >= 0) & (v_pos < img_row_aux)
            
            # Apply the mask to filter points
            filtered_pos_points = positive_x_points[mask_pos]
            u_pos = u_pos[mask_pos]
            v_pos = v_pos[mask_pos]
            
            feature_pos = filtered_pos_points[:, 0]  # Extract x values for the filtered points
            
            # Set values for the positive front map (min values = closest to origin)
            for i in range(len(u_pos)):
                if feature_pos[i] < front_positive_map[v_pos[i], u_pos[i]]:
                    front_positive_map[v_pos[i], u_pos[i]] = feature_pos[i]
                    front_positive_mask[v_pos[i], u_pos[i]] = 1
        
        # Process negative x points
        if len(negative_x_points) > 0:
            # Compute front-view coordinates
            u_neg = ((negative_x_points[:, 1] - W1) * scale_y).astype(int)
            v_neg = ((negative_x_points[:, 2] - H1) * scale_z).astype(int)
            
            # Flip y-axis to align with image coordinates
            v_neg = img_row_aux - v_neg
            
            # Ensure valid indices (within the map)
            mask_neg = (u_neg >= 0) & (u_neg < img_col) & (v_neg >= 0) & (v_neg < img_row_aux)
            
            # Apply the mask to filter points
            filtered_neg_points = negative_x_points[mask_neg]
            u_neg = u_neg[mask_neg]
            v_neg = v_neg[mask_neg]
            
            feature_neg = filtered_neg_points[:, 0]  # Extract x values for the filtered points
            
            # Set values for the negative front map (max values = closest to origin)
            for i in range(len(u_neg)):
                if feature_neg[i] > front_negative_map[v_neg[i], u_neg[i]]:
                    front_negative_map[v_neg[i], u_neg[i]] = -feature_neg[i]
                    front_negative_mask[v_neg[i], u_neg[i]] = 1
        
        # Remove inf values
        front_positive_map[front_positive_map == np.inf] = 0
        front_negative_map[front_negative_map == -np.inf] = 0
        
        # Center padding - calculate padding before and after
        padding_size = img_row - img_row_aux
        padding_before = padding_size // 2
        padding_after = padding_size - padding_before
        
        # Apply center padding
        self.front_positive_map = np.pad(front_positive_map, ((padding_before, padding_after), (0, 0)), mode='constant', constant_values=0)
        self.front_negative_map = np.pad(front_negative_map, ((padding_before, padding_after), (0, 0)), mode='constant', constant_values=0)
        self.front_positive_mask = np.pad(front_positive_mask, ((padding_before, padding_after), (0, 0)), mode='constant', constant_values=0)
        self.front_negative_mask = np.pad(front_negative_mask, ((padding_before, padding_after), (0, 0)), mode='constant', constant_values=0)


    def project_points_to_side_map(self, points):
        """
        Create a SIDE (x, z) projection given the PCD 
        
        Parameters:
        - points: (N, 4) array of LiDAR points (x, y, z, intensity)
        
        Updates:
        - self.side_positive_map: (w, h) array with the SIDE map projection where y > 0
        - self.side_positive_mask: (w, h) array with the SIDE mask projection where y > 0
        - self.side_negative_map: (w, h) array with the SIDE map projection where y < 0
        - self.side_negative_mask: (w, h) array with the SIDE mask projection where y < 0
        """
        
        L1, W1, H1, L2, W2, H2 = self.lidar_range
        img_row, img_col = self.image_size
        img_row_aux = self.aux_resol  # Temporary reduced row size
        
        # Cut the PCD to maintain aspect ratio
        L1 = -25
        L2 = 25
        mask_range = [L1, W1, H1, L2, W2, H2]
        points = mask_points_by_range(points, mask_range)

        # Define scaling factors
        range_x = L2 - L1
        range_z = H2 - H1
        scale_x = img_col / range_x
        scale_z = img_row_aux / range_z  # Use img_row_aux instead of img_row
        
        # Create empty side maps initialized for min/max operations
        side_positive_map = np.full((img_row_aux, img_col), np.inf)  # For positive y, we want minimum (closest to origin)
        side_negative_map = np.full((img_row_aux, img_col), -np.inf)  # For negative y, we want maximum (closest to origin)
        
        # Create empty masks for positive and negative y
        side_positive_mask = np.zeros((img_row_aux, img_col), dtype=np.uint8)
        side_negative_mask = np.zeros((img_row_aux, img_col), dtype=np.uint8)
        
        # Split points based on y value
        positive_y_points = points[points[:, 1] > 0]
        negative_y_points = points[points[:, 1] < 0]
        
        # Process positive y points
        if len(positive_y_points) > 0:
            # Compute side-view coordinates
            u_pos = ((positive_y_points[:, 0] - L1) * scale_x).astype(int)
            v_pos = ((positive_y_points[:, 2] - H1) * scale_z).astype(int)
            
            # Flip y-axis to align with image coordinates
            v_pos = img_row_aux - v_pos
            
            # Ensure valid indices (within the map)
            mask_pos = (u_pos >= 0) & (u_pos < img_col) & (v_pos >= 0) & (v_pos < img_row_aux)
            
            # Apply the mask to filter points
            filtered_pos_points = positive_y_points[mask_pos]
            u_pos = u_pos[mask_pos]
            v_pos = v_pos[mask_pos]
            
            feature_pos = filtered_pos_points[:, 1]  # Extract y values for the filtered points
            
            # Set values for the positive side map (min values = closest to origin)
            for i in range(len(u_pos)):
                if feature_pos[i] < side_positive_map[v_pos[i], u_pos[i]]:
                    side_positive_map[v_pos[i], u_pos[i]] = feature_pos[i]
                    side_positive_mask[v_pos[i], u_pos[i]] = 1
        
        # Process negative y points
        if len(negative_y_points) > 0:
            # Compute side-view coordinates
            u_neg = ((negative_y_points[:, 0] - L1) * scale_x).astype(int)
            v_neg = ((negative_y_points[:, 2] - H1) * scale_z).astype(int)
            
            # Flip y-axis to align with image coordinates
            v_neg = img_row_aux - v_neg
            
            # Ensure valid indices (within the map)
            mask_neg = (u_neg >= 0) & (u_neg < img_col) & (v_neg >= 0) & (v_neg < img_row_aux)
            
            # Apply the mask to filter points
            filtered_neg_points = negative_y_points[mask_neg]
            u_neg = u_neg[mask_neg]
            v_neg = v_neg[mask_neg]
            
            feature_neg = filtered_neg_points[:, 1]  # Extract y values for the filtered points
            
            # Set values for the negative side map (max values = closest to origin)
            for i in range(len(u_neg)):
                if feature_neg[i] > side_negative_map[v_neg[i], u_neg[i]]:
                    side_negative_map[v_neg[i], u_neg[i]] = -feature_neg[i]
                    side_negative_mask[v_neg[i], u_neg[i]] = 1
        
        # Remove inf values
        side_positive_map[side_positive_map == np.inf] = 0
        side_negative_map[side_negative_map == -np.inf] = 0
        
        # Center padding - calculate padding before and after
        padding_size = img_row - img_row_aux
        padding_before = padding_size // 2
        padding_after = padding_size - padding_before
        
        # Apply center padding
        self.side_positive_map = np.pad(side_positive_map, ((padding_before, padding_after), (0, 0)), mode='constant', constant_values=0)
        self.side_negative_map = np.pad(side_negative_map, ((padding_before, padding_after), (0, 0)), mode='constant', constant_values=0)
        self.side_positive_mask = np.pad(side_positive_mask, ((padding_before, padding_after), (0, 0)), mode='constant', constant_values=0)
        self.side_negative_mask = np.pad(side_negative_mask, ((padding_before, padding_after), (0, 0)), mode='constant', constant_values=0)


    def view_map(self, map='bev', outf='outf/', name=None):
        """
        Save FPV map perspectives
        
        Parameters:
        - map: (str) Desired map to visualize ('height_max', 'height_std', 'front_positive', 'front_negative' or 'side_positive').
        - outf: (str) Output folder
        - name: (str) Image save name
        """

        # Ensure output directory exists
        os.makedirs(outf, exist_ok=True)

        if map == 'height_max':
            # Copy map
            height_max_map = np.copy(self.input[0])

            # Scale from 0 to 255
            height_max_map_normalized = (height_max_map * 255).astype(np.uint8)

            # Apply gradient and save
            height_max_gradient_map = self.apply_gradient_map(height_max_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/height_max.png'
            cv2.imwrite(filename, height_max_gradient_map)

        elif map == 'height_std':
            # Copy map
            height_std_map = np.copy(self.input[1])

            # Scale from 0 to 255
            height_std_map_normalized = (height_std_map * 255).astype(np.uint8)

            # Apply gradient and save
            height_std_gradient_map = self.apply_gradient_map(height_std_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/height_std.png'
            cv2.imwrite(filename, height_std_gradient_map)

        elif map == 'front_positive':
            # Copy map
            front_positive_map = np.copy(self.input[2])
            
            # Scale from 0 to 255
            front_positive_map_normalized = (front_positive_map * 255).astype(np.uint8)

            # Apply gradient and save
            front_positive_gradient_map = self.apply_gradient_map(front_positive_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/front_positive_map.png'
            cv2.imwrite(filename, front_positive_gradient_map)

        elif map == 'front_negative':
            # Copy map
            front_negative_map = np.copy(self.input[3])
            
            # Scale from 0 to 255
            front_negative_map_normalized = (front_negative_map * 255).astype(np.uint8)

            # Apply gradient and save
            front_negative_gradient_map = self.apply_gradient_map(front_negative_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/front_negative_map.png'
            cv2.imwrite(filename, front_negative_gradient_map)

        elif map == 'side_positive':
            # Copy map
            side_positive_map = np.copy(self.input[4])
            
            # Scale from 0 to 255
            side_positive_map_normalized = (side_positive_map * 255).astype(np.uint8)

            # Apply gradient and save
            side_positive_gradient_map = self.apply_gradient_map(side_positive_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/side_positive_map.png'
            cv2.imwrite(filename, side_positive_gradient_map) 

        elif map == 'side_negative':
            # Copy map
            side_negative_map = np.copy(self.input[5])
            
            # Scale from 0 to 255
            side_negative_map_normalized = (side_negative_map * 255).astype(np.uint8)

            # Apply gradient and save
            side_negative_gradient_map = self.apply_gradient_map(side_negative_map_normalized)
            filename = f'{outf}/{name}.png' if name else f'{outf}/side_negative_map.png'
            cv2.imwrite(filename, side_negative_gradient_map)        


    def view_mask(self, map='bev', outf='outf/'):   
        """
        Save FPV masks perspectives

        - 0 values → White
        - 1 values → Blue

        Parameters:
        map : (str) Desired map to visualize ('height_max', 'height_std', 'front_positive', 'front_negative' or 'side_positive')
        outf : (str) Output folder where the images will be saved
        """

        # Select the correct map
        if map == 'height_max':
            mask = np.copy(self.height_max_mask)
            filename = f'{outf}height_max.png'
        elif map == 'height_std':
            mask = np.copy(self.height_std_mask)
            filename = f'{outf}height_std.png'
        elif map == 'front_positive':
            mask = np.copy(self.front_positive_mask)
            filename = f'{outf}front_positive.png'
        elif map == 'front_negative':
            mask = np.copy(self.front_negative_mask)
            filename = f'{outf}front_negative.png'
        elif map == 'side_positive':
            mask = np.copy(self.side_positive_mask)
            filename = f'{outf}side_positive.png'
        elif map == 'side_negative':
            mask = np.copy(self.side_negative_mask)
            filename = f'{outf}side_negative.png'
        else:
            raise ValueError("Invalid map type. Choose from ('height_max', 'height_std', 'front_positive', 'front_negative' or 'side_positive').")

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
            if alias == 'height_std':
                normalized_data = np.clip((data) / (max_val - min_val + 1e-8), 0, 1)
            else:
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
                "height_max": {"min": H1, "max": H2}, 
                "height_std": {"min": 0.0, "max": (H2 - H1)/2},
                "front_positive": {"min": 0.0, "max": L2},
                "front_negative": {"min": 0.0, "max": -L1}, 
                "side_positive": {"min": 0.0, "max": W2},
                "side_negative": {"min": 0.0, "max": -W1}
        }
    

    @staticmethod
    def alias(itr):
        """
        Assigns alias names based on index

        """
        alias_map = {0:'height_max', 1:'height_std', 2:'front_positive', 3:'front_negative', 4:'side_positive', 5:'side_negative'}
        return alias_map.get(itr, f"feature_{itr}")  # Default to feature_X if unknown