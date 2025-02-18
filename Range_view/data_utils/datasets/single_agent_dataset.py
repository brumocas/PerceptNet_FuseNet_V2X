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
    def __init__(self, params, visualize, train=True):
        super(SingleAgentDataset, self).__init__(params, visualize, train)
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