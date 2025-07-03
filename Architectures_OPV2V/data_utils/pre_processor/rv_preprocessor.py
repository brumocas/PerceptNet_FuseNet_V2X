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
from data_utils.pre_processor.base_preprocessor import \
    BasePreprocessor
from scipy.interpolate import griddata

class RVPreprocessor(BasePreprocessor):
    def __init__(self, preprocess_params, train):
        super(RVPreprocessor, self).__init__(preprocess_params, train)
        self.fov_up = self.params['args']['fov_up']
        self.fov_down = self.params['args']['fov_down']
        #self.azimuth_resolution = self.params['args']['azimuth_resolution']
        self.height = self.params['args']['height']
        self.aux_height = self.params['args']['aux_height']
        self.lidar_range = self.params['cav_lidar_range']
        self.width = self.params['args']['width']
        self.order = self.params['order']
        self.inclination_angles = np.linspace(np.radians(self.fov_up), np.radians(self.fov_down), self.height) # Compute inclination angles for range-view bins
        self.input = None
        self.normalization_params = None
        
        
    def process_pcd_projection(self, pcd_points):
        """
        Create a Range-View (RV) projection given the PCD

        Parameters:
        - pcd_points: (N, 4) array of LiDAR points (x, y, z, intensity).
        """

        # Remove the lidar points of the ego vehicle itself.
        pcd_points = mask_ego_points(pcd_points)
        
        # Process PCD
        self.project_pcd(pcd_points)

        # Shift RV image
        self.shift(self.params['shift'])

        # Interpolate 2D Range-View (RV) image
        if self.params['interpolate'] is True:
            self.interpolate()

        # Normalize input data
        self.normalize()

        # Return dict with data
        return {
            "input": self.input
        }
    

    def project_pcd(self, points):
        """
        Performs a Range-View (RV) projection with the given point cloud points 
        
        Parameters:
        - points: (N, 4) array of LiDAR points (x, y, z, intensity).
        """
        
        # Extract x, y, z coordinates and intensity
        x, y, z, intensity = points[:, 0], points[:, 1], points[:, 2], points[:, 3]
        
        # Compute Euclidean distance (range)
        r = np.sqrt(x**2 + y**2 + z**2)
        
        # Compute azimuth angle in radians
        azimuth = np.arctan2(y, x)
        
        # Normalize azimuth to [0, 2π]
        azimuth = (azimuth + 2 * np.pi) % (2 * np.pi)
        
        # Compute point inclination
        xy_norm = np.sqrt(x**2 + y**2)  # 2D norm in the x-y plane
        point_inclination = np.arctan2(z, xy_norm)
        
        # Map inclination angles to rows
        row_indices = np.argmin(np.abs(point_inclination[:, np.newaxis] - self.inclination_angles[np.newaxis, :]), axis=1)
        
        # Map azimuth to columns
        col_indices = np.floor((azimuth / (2 * np.pi)) * self.width).astype(int)
        
        # Clip indices to image bounds
        row_indices = np.clip(row_indices, 0, self.height - 1)
        col_indices = np.clip(col_indices, 0, self.width - 1)
        
        # Initialize the range-view and intensity-view images
        range_view = np.full((self.height, self.width), np.inf, dtype=np.float32)
        #intensity_view = np.zeros((self.height, self.width), dtype=np.float32)
        
        # Use advanced indexing to fill the range-view image with the nearest point's range
        np.minimum.at(range_view, (row_indices, col_indices), r)
        
        # Update intensity where the range value was updated
        valid_mask = range_view[row_indices, col_indices] == r
        #intensity_view[row_indices[valid_mask], col_indices[valid_mask]] = intensity[valid_mask]
        
        # Replace infinite values in range_view with zero for visualization
        range_view[range_view == np.inf] = 0
        
        # Calculate padding to reach final height of 640
        current_height = self.height
        target_height = self.aux_height
        total_padding = target_height - current_height
        pad_top = 0
        pad_bottom = total_padding - pad_top  # Handle odd padding amounts
        
        # Pad both range_view and intensity_view with zeros (only top and bottom)
        range_view_padded = np.pad(range_view, 
                                ((pad_top, pad_bottom), (0, 0)), 
                                mode='constant', 
                                constant_values=0)
        
        """
        intensity_view_padded = np.pad(intensity_view, 
                                    ((pad_top, pad_bottom), (0, 0)), 
                                    mode='constant', 
                                    constant_values=0)
        """
        
        # RV image with padding
        #self.input = np.array([range_view_padded, intensity_view_padded])
        self.input = np.array([range_view_padded])


    def shift(self, azimuth_shift_radians):
        """
        Shift a Range-View (RV) image and its associated labels horizontally based on an azimuth angle shift.

        Parameters:
        - azimuth_shift_radians: The azimuth angle shift in radians.

        Updates:
        - self.input: Shifts the range and intensity images.
        - self.labels: Adjusts bounding box positions accordingly.
        """
        height, width = self.input[0].shape

        assert self.aux_height == height
        assert self.width == width

        # Calculate pixel shift
        pixel_shift = int((azimuth_shift_radians / (2 * np.pi)) * width)

        # Perform circular shift on input data
        self.input[0] = np.roll(self.input[0], pixel_shift, axis=1)  # Shift range
        #self.input[1] = np.roll(self.input[1], pixel_shift, axis=1)  # Shift intensity


    def interpolate(self):
        """
        Interpolates missing (zero) values in a 3D stack of 2D LiDAR Range-View (RV) images.

        Updates:
        - self.input: Interpolates the 3D numpy data of the inputs.

        :Returns: 
        - self.input: Interpolated 3D numpy array, with NaNs replaced by the max value per channel.
        """

        for i in range(self.input.shape[0]):  # Iterate over each 2D range image
            range_image = self.input[i]  # Extract single 2D image
            h, w = range_image.shape
            x, y = np.meshgrid(np.arange(w), np.arange(h))  # Create grid coordinates

            # Identify valid (non-zero) points
            valid_mask = range_image > 0
            known_points = np.column_stack((x[valid_mask], y[valid_mask]))
            known_values = range_image[valid_mask]

            # Identify missing (zero) points
            missing_mask = range_image == 0
            missing_points = np.column_stack((x[missing_mask], y[missing_mask]))

            if known_points.shape[0] > 0:  # Ensure there are known points to interpolate from
                # Interpolate using 'linear' method
                interpolated_values = griddata(known_points, known_values, missing_points, method='linear')

                """
                # Handle NaNs (if large gaps exist) using nearest neighbor fallback
                if np.isnan(interpolated_values).any():
                    fallback_values = griddata(known_points, known_values, missing_points, method='nearest')
                    interpolated_values = np.where(np.isnan(interpolated_values), fallback_values, interpolated_values)
                """

                # Fill in the missing values
                range_image[missing_mask] = interpolated_values

            # Replace any remaining NaNs with the min value of the image
            range_image[np.isnan(range_image)] = np.nanmin(range_image)

        return self.input  # Return the modified array
        

    def view_map(self, colormap=None, resolution=255):
        """
        Convert a range-view (2D numpy array) to a map-like image using OpenCV.

        Parameters:
        - range_view: A 2D numpy array of shape (height, width) representing the range-view.
        - colormap: Optional colormap to apply. If None, a grayscale image is returned.

        Returns:
        - image: A numpy array representing the range-view map.
        """
        
        # Normalize range values to [0, resolution] for grayscale or colormap mapping
        range_image = cv2.normalize(self.input[0], None, 0, resolution, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        # Normalize range values to [0, resolution] for grayscale or colormap mapping
        #intensity_image = cv2.normalize(self.input[1], None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

        if colormap is None:
            # Create a grayscale image
            range_image = range_image
            #intensity_image = intensity_image
        elif colormap=="VIRIDIS":
            # Apply the colormap
            range_image = cv2.applyColorMap(range_image, cv2.COLORMAP_VIRIDIS)
            # Apply the colormap
            #intensity_image = cv2.applyColorMap(intensity_image, cv2.COLORMAP_VIRIDIS)

        #return range_image, intensity_image
        return range_image


    def normalize(self):
        """Normalize RV inputs using min-max scaling and update self.input."""
        
        if self.normalization_params is None:
            self.normalization_params = self.get_normalization_params()

        for i, data in enumerate(self.input):
            alias = self.alias(i)

            if alias not in self.normalization_params:
                raise KeyError(f"Missing normalization parameters for {alias}")

            min_val = self.normalization_params[alias]["min"]  # Scalar min
            max_val = self.normalization_params[alias]["max"]  # Scalar max

            # Min-Max Scaling (Updating `self.input` directly)
            self.input[i] = (data - min_val) / (max_val - min_val + 1e-8)


    def get_normalization_params(self):
        """Compute min and max normalization parameters, handling NaNs."""

        # TODO: Hard coded
        # Needs computation for your own dataset

        return {
            "range": {"min": 2.0280, "max": 120.0383}, 
            "intensity": {"min": 0.6196, "max": 0.9922}
        }


    @staticmethod
    def alias(itr):
        """Assigns alias names based on index"""
        #alias_map = {0: 'range', 1:'intensity'}
        alias_map = {0: 'range'}
        return alias_map.get(itr, f"feature_{itr}")  # Default to feature_X if unknown