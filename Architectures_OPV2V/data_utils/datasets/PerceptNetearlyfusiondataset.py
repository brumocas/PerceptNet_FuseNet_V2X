# -*- coding: utf-8 -*-
# Author: Bruno Costa <up202004966@fe.up.pt>

"""
Dataset class for Full-Perspective-View (FPV) Early Fusion
"""

import random
import math
import numpy as np
import torch
import cv2


from torch.utils.data import DataLoader
from collections import OrderedDict
from utils import box_utils
from data_utils.post_processor.bev_postprocessor import BEVPostprocessor
from data_utils.datasets import basedataset
from data_utils.pre_processor.PerceptNet_preprocessor import PerceptNetPreprocessor
from utils.pcd_utils import \
    mask_points_by_range, mask_ego_points, shuffle_points, \
    downsample_lidar_minimum
from utils.transformation_utils import x1_to_x2
from hypes_yaml.yaml_utils import *
from data_utils.augmentor.data_augmentor import DataAugmentor


class PerceptNetEarlyFusionDataset(basedataset.BaseDataset):
    """
    Dataset for Early Fusion perception under Full-Perspective-View (FPV) projections ('height_max', 'height_std', 'height_mean', 'front_positive', 'front_negative' or 'side_positive')
    """
    def __init__(self, params, train=True):
        super(PerceptNetEarlyFusionDataset, self).__init__(params, train)
        self.pre_processor = PerceptNetPreprocessor(preprocess_params=params['preprocess'], train=train)
        self.post_processor = BEVPostprocessor(postprocessor_params=params['postprocess'], train=train)
        self.eval_single_agent = False  # Param to test Single Agent using all GTS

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
            # check if the cav is within the communication range with ego
            distance = \
                math.sqrt((selected_cav_base['params']['lidar_pose'][0] \
                           - ego_lidar_pose[0]) ** 2 + (selected_cav_base['params']\
                                                        ['lidar_pose'][1] - ego_lidar_pose[1]) ** 2)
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
            np.zeros((self.params['postprocess']['max_num'], 7))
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


    def get_item_single_car(self, selected_cav_base, ego_pose):
        """
        Project the lidar and bbx to ego space first, and then do clipping.

        Parameters:
        selected_cav_base : dict
            The dictionary contains a single CAV's raw information.
        ego_pose : list
            The ego vehicle lidar pose under world coordinate.

        Returns:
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
        Custom collate function for batching FPV data and labels.

        Parameters:
        - batch: List of dataset samples.

        Returns:
        - output_dict: Dictionary with batched data.
        """
        output_dict = {'ego': {}}
        
        fpv_list = []
        label_list = []

        for sample in batch:
            ego_data = sample['ego']
            fpv_list.append(ego_data['fpv_dict'])
            label_list.append(ego_data['label_dict'])

        # Convert rv_list into a tensor
        fpv_batch = torch.from_numpy(np.array(fpv_list)) if isinstance(fpv_list[0], np.ndarray) else torch.stack(fpv_list)

        # Ensure label_list elements are converted to tensors correctly
        if isinstance(label_list[0], list) or isinstance(label_list[0], np.ndarray):  
            # Convert all labels into tensors
            label_list = [torch.tensor(np.array(lbl), dtype=torch.float32) for lbl in label_list]

        # Stack labels only if they have the same shape, else pad them
        try:
            label_batch = torch.stack(label_list)
        except RuntimeError:
            # Labels have varying sizes; pad to the max size in the batch
            max_shape = []
            # Get the maximum size for each dimension
            for dim_idx in range(max(lbl.ndim for lbl in label_list)):
                max_dim = max((lbl.shape[dim_idx] if dim_idx < lbl.ndim else 0) for lbl in label_list)
                max_shape.append(max_dim)
            
            # Ensure no dimensions are zero
            max_shape = [max(1, dim) for dim in max_shape]
            
            # Create zero-padded tensor
            label_batch = torch.zeros((len(label_list), *max_shape), dtype=torch.float32)
            
            for i, lbl in enumerate(label_list):
                # Handle the case where a label might have fewer dimensions
                if lbl.numel() > 0:  # Only try to copy if the tensor is not empty
                    # Create slices that match the actual shape of the label
                    slices = tuple(slice(0, min(s, max_shape[idx])) for idx, s in enumerate(lbl.shape))
                    # Create the destination slices in the padded tensor
                    dest_slices = (i,) + slices
                    # Copy the data, reshaping if necessary
                    if len(slices) < len(max_shape):
                        # Reshape lbl to match the expected dimensions
                        new_shape = lbl.shape + (1,) * (len(max_shape) - len(slices))
                        label_batch[dest_slices] = lbl.reshape(new_shape)
                    else:
                        label_batch[dest_slices] = lbl

        # Store batched data in output dictionary
        output_dict['ego'].update({'fpv_dict': fpv_batch, 'label_dict': label_batch})

        return output_dict

    def visualize(self, idx, outf):
        """
        Saves an image of the FPV input and labels from a given dataset index.

        Parameters:
        - idx: Index of the dataset sample.
        - outf: Output folder to save visualization results.
        """

        # Retrieve the Range-View input and labels
        ego_data = self.__getitem__(idx)['ego']
        fpv_input = ego_data['fpv_dict']
        fpv_labels = ego_data['label_dict']

        # Ensure output directory exists
        os.makedirs(outf, exist_ok=True)

        # Define output filenames
        name = f"scene_{idx}"

        # Visualize and save labels
        self.view_labels(fpv_labels, fpv_input[0], outf=os.path.join(outf, "label/"), name=name)

        # View hEight map and save
        self.pre_processor.view_map('height_max', outf=os.path.join(outf, "height_max/"), name=name)
        self.pre_processor.view_map('height_std', outf=os.path.join(outf, "height_std/"), name=name)
        self.pre_processor.view_map('height_mean', outf=os.path.join(outf, "height_mean/"), name=name)

        # View front map and save
        self.pre_processor.view_map('front_positive', outf=os.path.join(outf, "front_positive/"), name=name)
        self.pre_processor.view_map('front_negative', outf=os.path.join(outf, "front_negative/"), name=name)

        # View side map and save
        self.pre_processor.view_map('side_positive', outf=os.path.join(outf, "side_positive/"), name=name)
        self.pre_processor.view_map('side_negative', outf=os.path.join(outf, "side_negative/"), name=name)


    def view_labels(self, fpv_labels, bev_map=None, outf="outf", name=None):
        """
        Saves an image of the FPV label from a given map.

        Parameters:
        - fpv_labels: (N, 5) Array with the bev map labels.
        - bev_map: Optional base image for visualization. If None, a black background is used.
        - outf: Output folder.
        - name: Labeled map save name.
        """

        # Get Image Size
        img_row, img_col = self.post_processor.image_size  # Use defined BEV image size

        # Initialize Background Image
        if bev_map is None:
            labeled_image = np.zeros((img_row, img_col, 3), dtype=np.uint8)  # Black background
        else:
            # Convert BEV image to uint8 for visualization
            bev_map = np.copy(bev_map)  # Ensure modification doesn't affect original input

            # Normalize data for better visualization
            min_val = np.min(bev_map)
            max_val = np.max(bev_map)
            bev_map_normalized = ((bev_map - min_val)/(max_val - min_val) * 255).astype(np.uint8)

            # Get map image with gradient applied
            labeled_image = self.apply_gradient_map(bev_map_normalized)  # Use labeled_image instead of gradient_map

        # Draw Bounding Boxes & Labels
        for obj_id, xc, yc, w, h in fpv_labels:
            # Convert normalized center-format (xc, yc, w, h) back to (x_min, y_min, x_max, y_max)
            x_min = int((xc - w / 2) * self.post_processor.width)
            x_max = int((xc + w / 2) * self.post_processor.width)
            y_min = int((yc - h / 2) * self.post_processor.height)
            y_max = int((yc + h / 2) * self.post_processor.height)

            # Generate a unique color for each object ID
            color = (0, 255, 0)  # Default green

            # Draw bounding box with a thicker line
            cv2.rectangle(labeled_image, (x_min, y_min), (x_max, y_max), color, 1)  # Increase thickness

        # Ensure output directory exists
        os.makedirs(outf, exist_ok=True)
        
        # Save labeled image
        if name is not None:
            cv2.imwrite(os.path.join(outf, f"{name}.png"), labeled_image)
        else:
            cv2.imwrite(os.path.join(outf, f"label_example.png"), labeled_image)