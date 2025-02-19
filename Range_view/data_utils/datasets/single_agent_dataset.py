# -*- coding: utf-8 -*-
# Author: Bruno Costa <up202004966@fe.up.pt>

"""
Dataset class for single agent
"""

import random
import math
import numpy as np
import torch
import cv2

from torch.utils.data import DataLoader
from collections import OrderedDict
from utils import box_utils
from data_utils.post_processor.rv_postprocessor import RVPostprocessor
from data_utils.datasets import basedataset
from data_utils.pre_processor.rv_preprocessor import RVPreprocessor
from utils.pcd_utils import \
    mask_points_by_range, mask_ego_points, shuffle_points, \
    downsample_lidar_minimum
from utils.transformation_utils import x1_to_x2
from hypes_yaml.yaml_utils import *
from data_utils.augmentor.data_augmentor import DataAugmentor

class SingleAgentDataset(basedataset.BaseDataset):
    """
    This dataset is used for Single Agent perception under Range-View (RV) projections, where is only used the Ego vehicle for the detections.
    """
    def __init__(self, params, train=True):
        super(SingleAgentDataset, self).__init__(params, train)
        self.pre_processor = RVPreprocessor(preprocess_params=params['preprocess'], train=train)
        self.post_processor = RVPostprocessor(postprocessor_params=params['postprocess'], train=train)


    def __getitem__(self, idx):
        base_data_dict = self.retrieve_base_data(idx)

        processed_data_dict = OrderedDict()
        processed_data_dict['ego'] = {}

        ego_id = -1
        ego_lidar_pose = []

        # first find the ego vehicle's lidar pose
        for cav_id, cav_content in base_data_dict.items():
            if cav_content['ego']:
                ego_id = cav_id
                ego_lidar_pose = cav_content['params']['lidar_pose']
                break
        
        # Assert if ego vehicle was found
        assert ego_id != -1
        assert len(ego_lidar_pose) > 0

        projected_lidar_stack = []
        object_stack = []
        object_id_stack = []

        # Process Ego information
        for cav_id, selected_cav_base in base_data_dict.items():
            # Single Agent, only use ego info
            if cav_id == ego_id:                
                selected_cav_processed = self.get_item_single_car(
                    selected_cav_base,
                    ego_lidar_pose)
                # all these lidar and object coordinates are projected to ego
                projected_lidar_stack.append(
                    selected_cav_processed['projected_lidar'])
                object_stack.append(selected_cav_processed['object_bbx_center'])
                object_id_stack += selected_cav_processed['object_ids']

        # exclude all repetitive objects
        unique_indices = \
            [object_id_stack.index(x) for x in set(object_id_stack)]
        object_stack = np.vstack(object_stack)
        object_stack = object_stack[unique_indices]

        # make sure bounding boxes across all frames have the same number
        object_bbx_center = \
            np.zeros((self.params['postprocess']['max_num'], 7))
        mask = np.zeros(self.params['postprocess']['max_num'])
        object_bbx_center[:object_stack.shape[0], :] = object_stack
        mask[:object_stack.shape[0]] = 1

        # convert list to numpy array, (N, 4)
        projected_lidar_stack = np.vstack(projected_lidar_stack)

        # data augmentation
        """
        projected_lidar_stack, object_bbx_center, mask = \
            self.augment(projected_lidar_stack, object_bbx_center, mask)
        """

        # we do lidar filtering in the stacked lidar
        projected_lidar_stack = mask_points_by_range(projected_lidar_stack,
                                                     self.params['preprocess'][
                                                         'cav_lidar_range'])
        # augmentation may remove some of the bbx out of range
        object_bbx_center_valid = object_bbx_center[mask == 1]
        object_bbx_center_valid, range_mask = \
            box_utils.mask_boxes_outside_range_numpy(object_bbx_center_valid,
                                                     self.params['preprocess'][
                                                         'cav_lidar_range'],
                                                     self.params['postprocess'][
                                                         'order'],
                                                     return_mask=True
                                                     )
        mask[object_bbx_center_valid.shape[0]:] = 0
        object_bbx_center[:object_bbx_center_valid.shape[0]] = \
            object_bbx_center_valid
        object_bbx_center[object_bbx_center_valid.shape[0]:] = 0
        unique_indices = list(np.array(unique_indices)[range_mask])

        # Project 3D LiDAR data to 2D Range-View (RV) image
        self.pre_processor.process(projected_lidar_stack)

        # Interpolate 2D Range-View (RV) image
        if self.pre_processor.params['interpolate']:
            self.pre_processor.interpolate()

        # Project 3D Objects data to 2D Range-View (RV) image
        self.post_processor.project_labels(object_stack, object_id_stack, ego_id)

        # Shift pcd and lables
        shift = np.pi/2
        self.pre_processor.shift(shift)
        self.post_processor.shift_labels(shift)

        # Return Scene Range-View (RV) data
        processed_data_dict['ego'].update(
            {'rv_dict': self.pre_processor.input,
             'label_dict': self.post_processor.labels})

        return processed_data_dict


    def get_item_single_car(self, selected_cav_base, ego_pose):
        """
        Project the lidar and bbx to ego space first, and then do clipping.

        Parameters
        ----------
        selected_cav_base : dict
            The dictionary contains a single CAV's raw information.
        ego_pose : list
            The ego vehicle lidar pose under world coordinate.

        Returns
        -------
        selected_cav_processed : dict
            The dictionary contains the cav's processed information.
        """
        selected_cav_processed = {}

        # calculate the transformation matrix
        transformation_matrix = \
            x1_to_x2(selected_cav_base['params']['lidar_pose'],
                     ego_pose)

        # retrieve objects under ego coordinates
        object_bbx_center, object_bbx_mask, object_ids = \
            self.post_processor.generate_object_center(selected_cav_base, ego_pose)

        # filter lidar
        lidar_np = selected_cav_base['lidar_np']
        lidar_np = shuffle_points(lidar_np)
        # remove points that hit itself
        lidar_np = mask_ego_points(lidar_np)
        # project the lidar to ego space
        lidar_np[:, :3] = \
            box_utils.project_points_by_matrix_torch(lidar_np[:, :3],
                                                     transformation_matrix)

        selected_cav_processed.update(
            {'object_bbx_center': object_bbx_center[object_bbx_mask == 1],
             'object_ids': object_ids,
             'projected_lidar': lidar_np})

        return selected_cav_processed
    

    def collate_batch(self, batch):
        """
        Custom collate function for batching Range-View (RV) data and labels.

        Parameters:
        - batch: List of dataset samples.

        Returns:
        - output_dict: Dictionary with batched data.
        """
        output_dict = {'ego': {}}
        
        rv_list = []
        label_list = []

        for sample in batch:
            ego_data = sample['ego']
            rv_list.append(ego_data['rv_dict'])
            label_list.append(ego_data['label_dict'])

        # Convert rv_list into a tensor
        rv_batch = torch.from_numpy(np.array(rv_list)) if isinstance(rv_list[0], np.ndarray) else torch.stack(rv_list)

        # Ensure label_list elements are converted to tensors correctly
        if isinstance(label_list[0], list) or isinstance(label_list[0], np.ndarray):  
            # Convert all labels into tensors
            label_list = [torch.tensor(np.array(lbl), dtype=torch.float32) for lbl in label_list]

        # Stack labels only if they have the same shape, else pad them
        try:
            label_batch = torch.stack(label_list)
        except RuntimeError:
            # Labels have varying sizes; pad to the max size in the batch
            max_shape = list(max([lbl.shape for lbl in label_list], key=lambda x: np.prod(x)))
            label_batch = torch.zeros((len(label_list), *max_shape))  # Create zero-padded tensor
            for i, lbl in enumerate(label_list):
                slices = tuple(slice(0, s) for s in lbl.shape)
                label_batch[i][slices] = lbl  # Copy data into the padded tensor

        # Store batched data in output dictionary
        output_dict['ego'].update({'rv_dict': rv_batch, 'label_dict': label_batch})

        return output_dict


    def visualize(self, idx, outf):
        """
        Visualizes the Range-View (RV) input and labels from a given dataset index.

        Parameters:
        - idx: Index of the dataset sample.
        - outf: Output folder to save visualization results.

        Saves:
        - Range image in 'outf/range/scene{idx}.png'.
        - Intensity image in 'outf/intensity/scene{idx}.png'.
        - Label image in 'outf/labels/scene{idx}.png' (if applicable).
        """

        # Retrieve the Range-View input and labels
        ego_data = self.__getitem__(idx)['ego']
        rv_input = ego_data['rv_dict']
        rv_labels = ego_data['label_dict']

        # Generate visual representations
        range_img, intensity_img = self.view_map(rv_input=rv_input, colormap='VIRIDIS', resolution=511)

        # Define output filenames
        name = f"scene_{idx}"

        # Ensure the subdirectories exist
        os.makedirs(os.path.join(outf, "range"), exist_ok=True)
        os.makedirs(os.path.join(outf, "intensity"), exist_ok=True)
        os.makedirs(os.path.join(outf, "labels"), exist_ok=True)

        # Save range and intensity images
        cv2.imwrite(os.path.join(outf, f"range/{name}.png"), range_img)
        cv2.imwrite(os.path.join(outf, f"intensity/{name}.png"), intensity_img)

        # Visualize and save labels
        range_labels = self.view_labels(rv_labels, rv_input[0])

        if isinstance(range_labels, np.ndarray):
            cv2.imwrite(os.path.join(outf, f"labels/{name}.png"), range_labels)

    
    @staticmethod
    def view_map(rv_input=None, colormap=None, resolution=255):
        """
        Convert a range-view (2D numpy array) to a map-like image using OpenCV.
    
        Parameters:
        - rv_input: A 2D numpy array of shape (height, width) representing the range-view.
        - colormap: Optional colormap to apply. If None, a grayscale image is returned.

        Returns:
        - image: A numpy array representing the range-view map.
        """
        
        # Normalize range values to [0, resolution] for grayscale or colormap mapping
        range_image = cv2.normalize(rv_input[0], None, 0, resolution, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        # Normalize range values to [0, resolution] for grayscale or colormap mapping
        intensity_image = cv2.normalize(rv_input[1], None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

        if colormap is None:
            # Create a grayscale image
            range_image = range_image
            intensity_image = intensity_image
        elif colormap=="VIRIDIS":
            # Apply the colormap
            range_image = cv2.applyColorMap(range_image, cv2.COLORMAP_VIRIDIS)
            # Apply the colormap
            intensity_image = cv2.applyColorMap(intensity_image, cv2.COLORMAP_VIRIDIS)

        return range_image, intensity_image
    

    def view_labels(self, rv_labels, base_image=None):
        """
        Visualize 2D bounding boxes in the Range-View (RV) image.

        Parameters:
        - base_image: Optional 2D/3D base image (e.g., range/intensity view). If None, a black background is used.

        Returns:
        - labeled_image: The visualization with object bounding boxes.
        """
        
        # Get params
        height = self.pre_processor.params['args']['height']
        azimuth_resolution = self.pre_processor.params['args']['azimuth_resolution']
        width = int(np.floor(360/azimuth_resolution))
        
        # --- Initialize Background Image ---
        if base_image is None:
            labeled_image = np.zeros((height, width, 3), dtype=np.uint8)  # Black background
        else:
            # Normalize range values to [0, resolution] for grayscale or colormap mapping
            base_image = cv2.normalize(base_image, None, 0, 511, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            # Ensure base_image is uint8
            base_image = base_image.astype(np.uint8)

            # Convert grayscale to RGB if needed
            if len(base_image.shape) == 2:
                base_image = cv2.cvtColor(base_image, cv2.COLOR_GRAY2BGR)

            labeled_image = base_image.copy()

        # --- Draw Bounding Boxes & Labels ---
        for obj_id, x_min, y_min, x_max, y_max in rv_labels:
            # Adjust label to the image
            # Convert normalized coordinates to pixel values
            x_min = int(x_min * width)
            x_max = int(x_max * width)
            y_min = int(y_min * height)
            y_max = int(y_max * height)

            # Check if the bounding box is too far horizontally
            if (x_max - x_min) > (width / 2):
                # Split into two rectangles
                # Rectangle 1: From x_min to the left border
                cv2.rectangle(labeled_image, (0, y_min), (x_min, y_max), (0, 255, 0), 1)  # Left part (Green box)
                
                # Rectangle 2: From x_max to the right border
                cv2.rectangle(labeled_image, (x_max, y_min), (width, y_max), (0, 255, 0), 1)  # Right part (Green box)
            else:
                # Draw the original bounding box if not too wide
                cv2.rectangle(labeled_image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 1)  # Green box

        return labeled_image