# -*- coding: utf-8 -*-
# Author: Bruno Costa <up202004966@fe.up.pt>

"""
Convert lidar to rv
"""

import numpy as np
import torch
import cv2
from utils.pcd_utils import *
from data_utils.pre_processor.base_preprocessor import \
    BasePreprocessor

from scipy.interpolate import griddata

class RVPreprocessor(BasePreprocessor):
    def __init__(self, preprocess_params, train):
        super(RVPreprocessor, self).__init__(preprocess_params, train)
        self.fov_up = self.params['args']['fov_up']
        self.fov_down = self.params['args']['fov_down']
        self.azimuth_resolution = self.params["args"]["azimuth_resolution"]
        self.height = self.params["args"]["height"]
        self.lidar_range = self.params['cav_lidar_range']
        self.width = int(np.floor(360/self.azimuth_resolution))
        self.rv_input = None

    def process(self, pcd_points):
        """
        Create a Range-View (RV) projection

        Parameters:
        - pcd_points: (N, 4) array of LiDAR points (x, y, z, intensity).
        Returns:
        - range_view: A 2D numpy array (height, width) representing the range-view projection.
        - intensity_view: A 2D numpy array (height, width) representing the intensity channel.
        """

        # Remove the lidar points of the ego vehicle itself.
        points = mask_ego_points(pcd_points)

        # Extract x, y, z coordinates and intensity
        x, y, z, intensity = points[:, 0], points[:, 1], points[:, 2], points[:, 3]

        # Compute Euclidean distance (range)
        r = np.sqrt(x**2 + y**2 + z**2)

        # Compute azimuth angle in radians
        azimuth = np.arctan2(y, x)
        
        # Normalize azimuth to [0, 2π]
        azimuth = (azimuth + 2 * np.pi) % (2 * np.pi)

        # Compute inclination angles for range-view bins
        inclination_angles = np.linspace(np.radians(self.fov_up), np.radians(self.fov_down), self.height)

        # Compute point inclination
        xy_norm = np.sqrt(x**2 + y**2)  # 2D norm in the x-y plane
        point_inclination = np.arctan2(z, xy_norm)

        # Map inclination angles to rows
        row_indices = np.argmin(np.abs(point_inclination[:, np.newaxis] - inclination_angles[np.newaxis, :]), axis=1)

        # Map azimuth to columns
        col_indices = np.floor((azimuth / (2 * np.pi)) * self.width).astype(int)

        # Clip indices to image bounds
        row_indices = np.clip(row_indices, 0, self.height - 1)
        col_indices = np.clip(col_indices, 0, self.width - 1)

        # Initialize the range-view and intensity-view images
        range_view = np.full((self.height, self.width), np.inf, dtype=np.float32)
        intensity_view = np.zeros((self.height, self.width), dtype=np.float32)

        # Use advanced indexing to fill the range-view image with the nearest point's range
        np.minimum.at(range_view, (row_indices, col_indices), r)

        # Update intensity where the range value was updated
        valid_mask = range_view[row_indices, col_indices] == r
        intensity_view[row_indices[valid_mask], col_indices[valid_mask]] = intensity[valid_mask]

        # Replace infinite values in range_view with zero for visualization
        range_view[range_view == np.inf] = 0

        # Shift range image to the center
        range_view = self.shift_range_image_by_azimuth_radians(range_view, azimuth_shift_radians=np.pi/2)
        intensity_view = self.shift_range_image_by_azimuth_radians(intensity_view, azimuth_shift_radians=np.pi/2)

        self.rv_input = np.array([range_view, intensity_view])

        data_dict = {
            "rv_input": self.rv_input
        }
        return data_dict

    def shift_range_image_by_azimuth_radians(self, range_image, azimuth_shift_radians):
        """
        Shift a range image horizontally based on an azimuth angle shift in radians.

        Parameters:
        - range_image: A 2D numpy array of shape (height, width) representing the range image.
        - azimuth_shift_radians: The azimuth angle shift in radians.

        Returns:
        - shifted_range_image: The shifted range image.
        """
        height, width = range_image.shape

        assert self.height == height
        assert self.width == width
        
        # Calculate pixel shift
        pixel_shift = int((azimuth_shift_radians / (2 * np.pi)) * width)
        
        # Perform the circular shift
        shifted_range_image = np.roll(range_image, pixel_shift, axis=1)
        
        return shifted_range_image


    def interpolate(self):
        """
        Interpolates missing (zero) values in a 3D stack of 2D LiDAR range images.

        :return: Interpolated 3D numpy array (same shape as self.rv_input).
        """
        for i in range(self.rv_input.shape[0]):  # Iterate over each 2D range image
            range_image = self.rv_input[i]  # Extract single 2D image
            h, w = range_image.shape
            x, y = np.meshgrid(np.arange(w), np.arange(h))  # Create grid coordinates

            # Identify valid (non-zero) points
            valid_mask = range_image > 0
            known_points = np.column_stack((x[valid_mask], y[valid_mask]))
            known_values = range_image[valid_mask]

            # Identify missing (zero) points
            missing_mask = range_image == 0
            missing_points = np.column_stack((x[missing_mask], y[missing_mask]))

            # Interpolate using 'linear' method from ['linear', 'nearest', 'cubic']
            interpolated_values = griddata(known_points, known_values, missing_points, method='linear')

            # Handle NaNs (if large gaps exist) by falling back to nearest neighbor interpolation
            if np.isnan(interpolated_values).any():
                fallback_values = griddata(known_points, known_values, missing_points, method='nearest')
                interpolated_values = np.where(np.isnan(interpolated_values), fallback_values, interpolated_values)

            # Fill in the missing values (modify the original array in place)
            range_image[missing_mask] = interpolated_values

        return self.rv_input  # Return the modified array


    def range_view_to_map(self, colormap=None, smooth=False, resolution=255):
        """
        Convert a range-view (2D numpy array) to a map-like image using OpenCV.

        Parameters:
        - range_view: A 2D numpy array of shape (height, width) representing the range-view.
        - colormap: Optional colormap to apply. If None, a grayscale image is returned.

        Returns:
        - image: A numpy array representing the range-view map.
        """
        # Normalize range values to [0, resolution] for grayscale or colormap mapping
        range_image = cv2.normalize(self.rv_input[0], None, 0, resolution, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        # Normalize range values to [0, resolution] for grayscale or colormap mapping
        intensity_image = cv2.normalize(self.rv_input[1], None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

        if colormap is None:
            # Create a grayscale image
            range_image = range_image
            intensity_image = intensity_image
        elif colormap=="VIRIDIS":
            # Apply the colormap
            range_image = cv2.applyColorMap(range_image, cv2.COLORMAP_VIRIDIS)
            # Apply the colormap
            intensity_image = cv2.applyColorMap(intensity_image, cv2.COLORMAP_VIRIDIS)

        if smooth is True:
            # Close operation
            kernel = np.ones((3,3),np.uint8)
            range_image = cv2.morphologyEx(range_image, cv2.MORPH_CLOSE, kernel)
            intensity_image = cv2.morphologyEx(intensity_image, cv2.MORPH_CLOSE, kernel)
        
        return range_image, intensity_image