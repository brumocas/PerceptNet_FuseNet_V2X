# -*- coding: utf-8 -*-
# Author: Bruno Costa <up202004966@fe.up.pt>

"""
Dataset class for Full-Perspective-View (FPV) Early Fusion
"""

import random
import math
import os
import cv2
from collections import OrderedDict

import numpy as np
import torch
import open3d as o3d
from torch.utils.data import DataLoader

import data_utils.datasets
from utils import box_utils
from data_utils.datasets import basedataset
from data_utils.post_processor.bev_postprocessor import BEVPostprocessor
from data_utils.pre_processor.fpv_preprocessor import FPVPreprocessor
from utils.pcd_utils import mask_points_by_range


class FPVEarlyFusionDataset(basedataset.BaseDataset):
    """
    Dataset for Early Fusion perception under Full-Perspective-View (FPV) projections ('height_max', 'height_std', 'front_positive', 'front_negative' or 'side_positive')
    """
    def __init__(self, params, train=True, visualize=False,):
        super(FPVEarlyFusionDataset, self).__init__(params, train)
        self.pre_processor = FPVPreprocessor(preprocess_params=params['preprocess'], train=train)
        self.post_processor = BEVPostprocessor(postprocessor_params=params['postprocess'], train=train)
        self.visualize_data = visualize
        self.eval_single_agent = False  # Parameter to test Single Agent using all GTS

    def __getitem__(self, idx):
        base_data_dict = self.retrieve_base_data(idx)

        processed_data_dict = OrderedDict()
        processed_data_dict['ego'] = {}

        ego_id = float("inf")
        ego_lidar_pose = []

        # first find the ego vehicle's lidar pose
        for cav_id, cav_content in base_data_dict.items():
            if cav_content['ego']:
                ego_id = cav_id
                ego_lidar_pose = cav_content['params']['lidar_pose']
                break

        assert ego_id != float("inf")
        assert len(ego_lidar_pose) > 0

        projected_lidar_stack = []
        object_stack = []
        object_id_stack = []

        # loop over all CAVs to process information
        for cav_id, selected_cav_base in base_data_dict.items():
            # check if the cav is within the communication range with ego
            distance = \
                math.sqrt((selected_cav_base['params']['lidar_pose'][0] -
                           ego_lidar_pose[0]) ** 2 + (
                                  selected_cav_base['params'][
                                      'lidar_pose'][1] - ego_lidar_pose[
                                      1]) ** 2)
            if distance > self.params['max_distance_to_ego']:
                continue

            selected_cav_processed = self.get_item_single_car(
                selected_cav_base,
                ego_lidar_pose)

            if not self.eval_single_agent:
                # all these lidar and object coordinates are projected to ego
                projected_lidar_stack.append(
                    selected_cav_processed['projected_lidar'])
            elif cav_id == ego_id:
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

        # Store the unique object IDs
        unique_object_ids = [object_id_stack[i] for i in unique_indices]

        # make sure bounding boxes across all frames have the same number
        object_bbx_center = \
            np.zeros((self.params['postprocess']['max_num'], 8))
        mask = np.zeros(self.params['postprocess']['max_num'])
        object_bbx_center[:object_stack.shape[0], :] = object_stack
        mask[:object_stack.shape[0]] = 1

        # convert list to numpy array, (N, 4)
        projected_lidar_stack = np.vstack(projected_lidar_stack)

        # data augmentation
        if self.train:
            i = 0
            while True:
                projected_lidar_stack_aug, object_bbx_center_aug, mask_aug = \
                    self.augment(np.copy(projected_lidar_stack), np.copy(object_bbx_center), np.copy(mask))

                # Filter LiDAR points based on range
                projected_lidar_stack_aug = mask_points_by_range(projected_lidar_stack_aug,
                                                            self.params['preprocess']['cav_lidar_range'])
                
                # Keep only valid bounding boxes
                object_bbx_center_valid = object_bbx_center_aug[mask_aug == 1]
                object_bbx_center_valid, range_mask = \
                    box_utils.mask_boxes_outside_range_numpy(object_bbx_center_valid,
                                                            self.params['preprocess']['cav_lidar_range'],
                                                            self.params['postprocess']['order'],
                                                            return_mask=True)
                i += 1
                if (len(object_bbx_center_valid) !=0) or (i > 100):
                    break
        else:
            projected_lidar_stack_aug, object_bbx_center_aug, mask_aug = \
                    self.augment(np.copy(projected_lidar_stack), np.copy(object_bbx_center), np.copy(mask))

            # Filter LiDAR points based on range
            projected_lidar_stack_aug = mask_points_by_range(projected_lidar_stack_aug,
                                                        self.params['preprocess']['cav_lidar_range'])
            
            # Keep only valid bounding boxes
            object_bbx_center_valid = object_bbx_center_aug[mask_aug == 1]
            object_bbx_center_valid, range_mask = \
                box_utils.mask_boxes_outside_range_numpy(object_bbx_center_valid,
                                                        self.params['preprocess']['cav_lidar_range'],
                                                        self.params['postprocess']['order'],
                                                        return_mask=True)
                                                    
        mask[object_bbx_center_valid.shape[0]:] = 0
        object_bbx_center[:object_bbx_center_valid.shape[0]] = \
            object_bbx_center_valid
        object_bbx_center[object_bbx_center_valid.shape[0]:] = 0

        # Get the final object IDs based on the range mask
        final_object_ids = [unique_object_ids[i] for i in range(len(range_mask)) if range_mask[i]]

        # Visualize the point cloud and detections
        if self.visualize_data:
            self.visualize_point_cloud(np.vstack(projected_lidar_stack_aug), object_bbx_center_valid, final_object_ids)

        # Project 3D LiDAR data to 2D BEV image
        self.pre_processor.process_pcd_projection(projected_lidar_stack_aug)

        # Project 3D Objects to 2D BEV image
        if (len(object_bbx_center_valid) !=0):
            self.post_processor.project_labels_to_bev(object_bbx_center_valid, 
                                                    final_object_ids, 
                                                    ego_id)
        else:
            labels = []
            labels.append((0, 0.0, 0.0, 0.0, 0.0))
            # Add a label with zeros
            self.post_processor.labels = labels

        # Return Scene TPV data
        processed_data_dict['ego'].update(
            {'fpv_dict': self.pre_processor.input,
             'label_dict': self.post_processor.labels})

        return processed_data_dict