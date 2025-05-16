# -*- coding: utf-8 -*-
# Author: Runsheng Xu <rxx3386@ucla.edu>
# License: TDG-Attribution-NonCommercial-NoDistrib

"""
Basedataset class for all kinds of fusion.
"""

import os
import math
import random
import open3d as o3d
import cv2
from collections import OrderedDict

import torch
import numpy as np
from torch.utils.data import Dataset

import utils.pcd_utils as pcd_utils
from data_utils.augmentor.data_augmentor import DataAugmentor
from hypes_yaml.yaml_utils import load_yaml
from utils import box_utils
from utils.transformation_utils import x1_to_x2
from data_utils import SUPER_CLASS_MAP
from utils.pcd_utils import mask_ego_points, shuffle_points
from utils.transformation_utils import x1_to_x2

class BaseDataset(Dataset):
    """
    Base dataset for all kinds of fusion. Mainly used to initialize the
    database and associate the __get_item__ index with the correct timestamp
    and scenario.

    Parameters
    __________
    params : dict
        The dictionary contains all parameters for training/testing.

    visualize : false
        If set to true, the raw point cloud will be saved in the memory
        for visualization.

    Attributes
    ----------
    scenario_database : OrderedDict
        A structured dictionary contains all file information.

    len_record : list
        The list to record each scenario's data length. This is used to
        retrieve the correct index during training.

    pre_processor : opencood.pre_processor
        Used to preprocess the raw data.

    post_processor : opencood.post_processor
        Used to generate training labels and convert the model outputs to
        bbx formats.

    data_augmentor : opencood.data_augmentor
        Used to augment data.

    """

    def __init__(self, params, train=True):
        self.params = params
        self.train = train

        # Only used in val
        self.dataset_mode = params['dataset_mode']
        assert self.dataset_mode in ['vc', 'ic', 'v2v', 'i2i']

        self.pre_processor = None
        self.post_processor = None
        self.data_augmentor = DataAugmentor(params['data_augment'],
                                            train)
        self.class_names = SUPER_CLASS_MAP.keys()
        self.build_inverse_super_class_map()
        self.build_class_name2int_map()
        # if the training/testing include noisy setting
        if 'wild_setting' in params:
            self.seed = params['wild_setting']['seed']
            # whether to add time delay
            self.async_flag = params['wild_setting']['async']
            self.async_mode = \
                'sim' if 'async_mode' not in params['wild_setting'] \
                    else params['wild_setting']['async_mode']
            self.async_overhead = params['wild_setting']['async_overhead']

            # localization error
            self.loc_err_flag = params['wild_setting']['loc_err']
            self.xyz_noise_std = params['wild_setting']['xyz_std']
            self.ryp_noise_std = params['wild_setting']['ryp_std']

            # transmission data size
            self.data_size = \
                params['wild_setting']['data_size'] \
                    if 'data_size' in params['wild_setting'] else 0
            self.transmission_speed = \
                params['wild_setting']['transmission_speed'] \
                    if 'transmission_speed' in params['wild_setting'] else 27
            self.backbone_delay = \
                params['wild_setting']['backbone_delay'] \
                    if 'backbone_delay' in params['wild_setting'] else 0

        else:
            self.async_flag = False
            self.async_overhead = 0  # ms
            self.async_mode = 'sim'
            self.loc_err_flag = False
            self.xyz_noise_std = 0
            self.ryp_noise_std = 0
            self.data_size = 0  # Mb (Megabits)
            self.transmission_speed = 27  # Mbps
            self.backbone_delay = 0  # ms

        if self.train:
            root_dir = params['root_dir']
        else:
            root_dir = params['validate_dir']

        if 'train_params' not in params or \
                'max_cav' not in params['train_params']:
            self.max_cav = 4
        else:
            self.max_cav = params['train_params']['max_cav']

        # first load all paths of different scenarios
        self.scenario_folders = sorted([os.path.join(root_dir, x)
                                        for x in os.listdir(root_dir) if
                                        os.path.isdir(
                                            os.path.join(root_dir, x))])
        if not self.train and self.dataset_mode != "v2v":
            self.scenario_folders = [scenario_folder for scenario_folder in
                                     self.scenario_folders if "2023-04-07" not in scenario_folder.split("/")[-1]]

        # Structure: {scenario_id : {cav_1 : {timestamp1 : {yaml: path,
        # lidar: path, cameras:list of path}}}}
        self.reinitialize()

    def build_inverse_super_class_map(self):
        self.INVERSE_SUPER_CLASS_MAP = {}
        for super_class_name in SUPER_CLASS_MAP.keys():
            for class_name in SUPER_CLASS_MAP[super_class_name]:
                self.INVERSE_SUPER_CLASS_MAP[class_name] = super_class_name

    def build_class_name2int_map(self):
        self.class_name2int = {}
        for i, class_name in enumerate(self.class_names):
            self.class_name2int[class_name] = i + 1

    def reinitialize(self):
        self.scenario_database = OrderedDict()
        self.len_record = []
        count = 0
        # loop over all scenarios
        for (i, scenario_folder) in enumerate(self.scenario_folders):
            cav_list = sorted([x for x in os.listdir(scenario_folder)
                               if os.path.isdir(
                    os.path.join(scenario_folder, x))])

            if self.train:
                random.shuffle(cav_list)
                # hard coded to finetune model for specific collaboration modes
            else:
                if self.dataset_mode == 'vc':
                    cav_list = [idx for idx in cav_list if int(idx) >= 0] + \
                               [idx for idx in cav_list if int(idx) < 0]
                elif self.dataset_mode == 'v2v':
                    cav_list = [idx for idx in cav_list if int(idx) >= 0]
                elif self.dataset_mode == 'ic':
                    cav_list = [idx for idx in cav_list if int(idx) < 0] + \
                               [idx for idx in cav_list if int(idx) >= 0]
                elif self.dataset_mode == 'i2i':
                    cav_list = [idx for idx in cav_list if int(idx) < 0]
                else:
                    raise ValueError(f"{self.dataset_mode} must be either 'vc', 'v2v', or 'vc'")
                if len(cav_list) == 0:
                    continue
            i = count
            count += 1
            self.scenario_database.update({i: OrderedDict()})
            # at least 1 cav should show up
            assert len(cav_list) > 0

            # roadside unit data's id is always negative, so here we want to
            # make sure they will be in the end of the list as they shouldn't
            # be ego vehicle.
            # if int(cav_list[0]) < 0:
            #     cav_list = cav_list[1:] + [cav_list[0]]

            # loop over all CAV data
            for (j, cav_id) in enumerate(cav_list):
                if j > self.max_cav - 1:
                    print('too many cavs')
                    break
                self.scenario_database[i][cav_id] = OrderedDict()

                # save all yaml files to the dictionary
                cav_path = os.path.join(scenario_folder, cav_id)

                # use the frame number as key, the full path as the values
                yaml_files = \
                    sorted([os.path.join(cav_path, x)
                            for x in os.listdir(cav_path) if
                            x.endswith('.yaml') and 'additional' not in x])
                timestamps = self.extract_timestamps(yaml_files)

                for timestamp in timestamps:
                    self.scenario_database[i][cav_id][timestamp] = \
                        OrderedDict()

                    yaml_file = os.path.join(cav_path,
                                             timestamp + '.yaml')
                    lidar_file = os.path.join(cav_path,
                                              timestamp + '.bin')
                    camera_files = self.load_camera_files(cav_path, timestamp)

                    self.scenario_database[i][cav_id][timestamp]['yaml'] = \
                        yaml_file
                    self.scenario_database[i][cav_id][timestamp]['lidar'] = \
                        lidar_file
                    self.scenario_database[i][cav_id][timestamp]['camera0'] = \
                        camera_files
                # Assume all cavs will have the same timestamps length. Thus
                # we only need to calculate for the first vehicle in the
                # scene.
                if j == 0:
                    # we regard the agent with the minimum id as the ego
                    self.scenario_database[i][cav_id]['ego'] = True
                    if not self.len_record:
                        self.len_record.append(len(timestamps))
                    else:
                        prev_last = self.len_record[-1]
                        self.len_record.append(prev_last + len(timestamps))
                else:
                    self.scenario_database[i][cav_id]['ego'] = False

    def __len__(self):
        return self.len_record[-1]

    def __getitem__(self, idx):
        """
        Abstract method, needs to be define by the children class.
        """
        pass
    
    def retrieve_base_data(self, idx, cur_ego_pose_flag=True):
        """
        Given the index, return the corresponding data.

        Parameters
        ----------
        idx : int
            Index given by dataloader.

        cur_ego_pose_flag : bool
            Indicate whether to use current timestamp ego pose to calculate
            transformation matrix. If set to false, meaning when other cavs
            project their LiDAR point cloud to ego, they are projecting to
            past ego pose.

        Returns
        -------
        data : dict
            The dictionary contains loaded yaml params and lidar data for
            each cav.
        """
        # we loop the accumulated length list to see get the scenario index
        scenario_index = 0
        for i, ele in enumerate(self.len_record):
            if idx < ele:
                scenario_index = i
                break
        scenario_database = self.scenario_database[scenario_index]

        # check the timestamp index
        timestamp_index = idx if scenario_index == 0 else \
            idx - self.len_record[scenario_index - 1]
        # retrieve the corresponding timestamp key
        timestamp_key = self.return_timestamp_key(scenario_database,
                                                  timestamp_index)
        # calculate distance to ego for each cav
        ego_cav_content = \
            self.calc_dist_to_ego(scenario_database, timestamp_key)

        data = OrderedDict()
        # load files for all CAVs
        for cav_id, cav_content in scenario_database.items():
            data[cav_id] = OrderedDict()
            data[cav_id]['ego'] = cav_content['ego']

            # calculate delay for this vehicle
            timestamp_delay = \
                self.time_delay_calculation(cav_content['ego'])

            if timestamp_index - timestamp_delay <= 0:
                timestamp_delay = timestamp_index
            timestamp_index_delay = max(0, timestamp_index - timestamp_delay)
            timestamp_key_delay = self.return_timestamp_key(scenario_database,
                                                            timestamp_index_delay)
            # add time delay to vehicle parameters
            data[cav_id]['time_delay'] = timestamp_delay
            # load the corresponding data into the dictionary
            data[cav_id]['params'] = self.reform_param(cav_content,
                                                       ego_cav_content,
                                                       timestamp_key,
                                                       timestamp_key_delay,
                                                       cur_ego_pose_flag)
            data[cav_id]['lidar_np'] = \
                pcd_utils.load_lidar_bin(
                    cav_content[timestamp_key_delay]['lidar'],
                    zero_intensity=True)
            data[cav_id]['folder_name'] = \
                cav_content[timestamp_key_delay]['lidar'].split('/')[-3]
            data[cav_id]['index'] = timestamp_index
            data[cav_id]['cav_id'] = int(cav_id)
            # hard coded, no intensity
        return data

    @staticmethod
    def extract_timestamps(yaml_files):
        """
        Given the list of the yaml files, extract the mocked timestamps.

        Parameters
        ----------
        yaml_files : list
            The full path of all yaml files of ego vehicle

        Returns
        -------
        timestamps : list
            The list containing timestamps only.
        """
        timestamps = []

        for file in yaml_files:
            res = file.split('/')[-1]

            timestamp = res.replace('.yaml', '')
            timestamps.append(timestamp)

        return timestamps

    @staticmethod
    def return_timestamp_key(scenario_database, timestamp_index):
        """
        Given the timestamp index, return the correct timestamp key, e.g.
        2 --> '000078'.

        Parameters
        ----------
        scenario_database : OrderedDict
            The dictionary contains all contents in the current scenario.

        timestamp_index : int
            The index for timestamp.

        Returns
        -------
        timestamp_key : str
            The timestamp key saved in the cav dictionary.
        """
        # get all timestamp keys
        timestamp_keys = list(scenario_database.items())[0][1]
        # retrieve the correct index
        timestamp_key = list(timestamp_keys.items())[timestamp_index][0]

        return timestamp_key

    def calc_dist_to_ego(self, scenario_database, timestamp_key):
        """
        Calculate the distance to ego for each cav.
        """
        ego_lidar_pose = None
        ego_cav_content = None
        # Find ego pose first
        for cav_id, cav_content in scenario_database.items():
            if cav_content['ego']:
                ego_cav_content = cav_content
                ego_lidar_pose = \
                    load_yaml(cav_content[timestamp_key]['yaml'])['lidar_pose']
                break

        assert ego_lidar_pose is not None

        # calculate the distance
        for cav_id, cav_content in scenario_database.items():
            cur_lidar_pose = \
                load_yaml(cav_content[timestamp_key]['yaml'])['lidar_pose']
            distance = \
                math.sqrt((cur_lidar_pose[0] -
                           ego_lidar_pose[0]) ** 2 +
                          (cur_lidar_pose[1] - ego_lidar_pose[1]) ** 2)
            cav_content['distance_to_ego'] = distance
            scenario_database.update({cav_id: cav_content})

        return ego_cav_content

    def time_delay_calculation(self, ego_flag):
        """
        Calculate the time delay for a certain vehicle.

        Parameters
        ----------
        ego_flag : boolean
            Whether the current cav is ego.

        Return
        ------
        time_delay : int
            The time delay quantization.
        """
        # there is not time delay for ego vehicle
        if ego_flag:
            return 0
        # time delay real mode
        if self.async_mode == 'real':
            # in the real mode, time delay = systematic async time + data
            # transmission time + backbone computation time
            overhead_noise = np.random.uniform(0, self.async_overhead)
            tc = self.data_size / self.transmission_speed * 1000
            time_delay = int(overhead_noise + tc + self.backbone_delay)
        elif self.async_mode == 'sim':
            # in the simulation mode, the time delay is constant
            time_delay = np.abs(self.async_overhead)

        # the data is 10 hz for both opv2v and v2x-set
        # todo: it may not be true for other dataset like DAIR-V2X and V2X-Sim
        time_delay = time_delay // 100
        return time_delay if self.async_flag else 0

    def add_loc_noise(self, pose, xyz_std, ryp_std):
        """
        Add localization noise to the pose.

        Parameters
        ----------
        pose : list
            x,y,z,roll,yaw,pitch

        xyz_std : float
            std of the gaussian noise on xyz

        ryp_std : float
            std of the gaussian noise
        """
        if not self.train:
            np.random.seed(self.seed)
        xyz_noise = np.random.normal(0, xyz_std, 3)
        ryp_std = np.random.normal(0, ryp_std, 3)
        noise_pose = [pose[0] + xyz_noise[0],
                      pose[1] + xyz_noise[1],
                      pose[2] + xyz_noise[2],
                      pose[3],
                      pose[4] + ryp_std[1],
                      pose[5]]
        return noise_pose
    
    def reform_param(self, cav_content, ego_content, timestamp_cur,
                     timestamp_delay, cur_ego_pose_flag):
        """
        Reform the data params with current timestamp object groundtruth and
        delay timestamp LiDAR pose for other CAVs.

        Parameters
        ----------
        cav_content : dict
            Dictionary that contains all file paths in the current cav/rsu.

        ego_content : dict
            Ego vehicle content.

        timestamp_cur : str
            The current timestamp.

        timestamp_delay : str
            The delayed timestamp.

        cur_ego_pose_flag : bool
            Whether use current ego pose to calculate transformation matrix.

        Return
        ------
        The merged parameters.
        """
        cur_params = load_yaml(cav_content[timestamp_cur]['yaml'])
        delay_params = load_yaml(cav_content[timestamp_delay]['yaml'])

        cur_ego_params = load_yaml(ego_content[timestamp_cur]['yaml'])
        delay_ego_params = load_yaml(ego_content[timestamp_delay]['yaml'])

        # we need to calculate the transformation matrix from cav to ego
        # at the delayed timestamp
        delay_cav_lidar_pose = delay_params['lidar_pose']
        delay_ego_lidar_pose = delay_ego_params["lidar_pose"]

        cur_ego_lidar_pose = cur_ego_params['lidar_pose']
        cur_cav_lidar_pose = cur_params['lidar_pose']

        if not cav_content['ego'] and self.loc_err_flag:
            delay_cav_lidar_pose = self.add_loc_noise(delay_cav_lidar_pose,
                                                      self.xyz_noise_std,
                                                      self.ryp_noise_std)
            cur_cav_lidar_pose = self.add_loc_noise(cur_cav_lidar_pose,
                                                    self.xyz_noise_std,
                                                    self.ryp_noise_std)

        if cur_ego_pose_flag:
            transformation_matrix = x1_to_x2(delay_cav_lidar_pose,
                                             cur_ego_lidar_pose)
            spatial_correction_matrix = np.eye(4)
        else:
            transformation_matrix = x1_to_x2(delay_cav_lidar_pose,
                                             delay_ego_lidar_pose)
            spatial_correction_matrix = x1_to_x2(delay_ego_lidar_pose,
                                                 cur_ego_lidar_pose)
        # This is only used for late fusion, as it did the transformation
        # in the postprocess, so we want the gt object transformation use
        # the correct one
        gt_transformation_matrix = x1_to_x2(cur_cav_lidar_pose,
                                            cur_ego_lidar_pose)
        # Map each category class name to a supper class name; Group similar classes to a super class
        self.map_class_name_to_super_class_name(cur_params['vehicles'])

        # we always use current timestamp's gt bbx to gain a fair evaluation
        delay_params['vehicles'] = self.filter_boxes_by_class(
            cur_params['vehicles'])
        delay_params['transformation_matrix'] = transformation_matrix
        delay_params['gt_transformation_matrix'] = \
            gt_transformation_matrix
        delay_params['spatial_correction_matrix'] = spatial_correction_matrix

        return delay_params

    def filter_boxes_by_class(self, object_dict):
        filtered_object_dict = OrderedDict()
        for obj_id, obj in object_dict.items():
            if obj['obj_type'].lower() in self.class_names:
                # Map class name (string) to int (np.array with shape (1,))
                obj['obj_type'] = np.array(
                    [self.class_name2int[obj['obj_type'].lower()]])
                filtered_object_dict[obj_id] = obj
        return filtered_object_dict


    def map_class_name_to_super_class_name(self, object_dict):
        new_object_dict = OrderedDict()
        for obj_id, obj in object_dict.items():
            if obj['obj_type'] not in self.INVERSE_SUPER_CLASS_MAP:
                continue
            obj['obj_type'] = self.INVERSE_SUPER_CLASS_MAP[obj['obj_type']]
            new_object_dict[obj_id] = obj
        return new_object_dict

    @staticmethod
    def load_camera_files(cav_path, timestamp):
        """
        Retrieve the paths to all camera files.

        Parameters
        ----------
        cav_path : str
            The full file path of current cav.

        timestamp : str
            Current timestamp

        Returns
        -------
        camera_files : list
            The list containing all camera png file paths.
        """
        camera0_file = os.path.join(cav_path,
                                    timestamp + '_camera0.png')
        camera1_file = os.path.join(cav_path,
                                    timestamp + '_camera1.png')
        camera2_file = os.path.join(cav_path,
                                    timestamp + '_camera2.png')
        camera3_file = os.path.join(cav_path,
                                    timestamp + '_camera3.png')
        return [camera0_file, camera1_file, camera2_file, camera3_file]
    
    def augment(self, lidar_np, object_bbx_center, object_bbx_mask,
                flip=None, rotation=None, scale=None):
        """
        Given the raw point cloud, augment by flipping and rotation.

        Parameters
        ----------
        lidar_np : np.ndarray
            (n, 4) shape

        object_bbx_center : np.ndarray
            (n, 8) shape to represent bbx's x, y, z, h, w, l, yaw, class

        object_bbx_mask : np.ndarray
            Indicate which elements in object_bbx_center are padded.
        """
        tmp_dict = {'lidar_np': lidar_np,
                    'object_bbx_center': object_bbx_center[:, :7],
                    'object_bbx_mask': object_bbx_mask,
                    'flip': flip,
                    'noise_rotation': rotation,
                    'noise_scale': scale}
        tmp_dict = self.data_augmentor.forward(tmp_dict)

        lidar_np = tmp_dict['lidar_np']
        object_bbx_center[:, :7] = tmp_dict['object_bbx_center']
        object_bbx_mask = tmp_dict['object_bbx_mask']

        return lidar_np, object_bbx_center, object_bbx_mask
    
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
            self.post_processor.generate_object_center([selected_cav_base],
                                                       ego_pose)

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
            labeled_image = self.pre_processor.apply_gradient_map(bev_map_normalized)  # Use labeled_image instead of gradient_map

        # Draw Bounding Boxes & Labels
        for obj_id, xc, yc, w, h in fpv_labels:
            # Convert normalized center-format (xc, yc, w, h) back to (x_min, y_min, x_max, y_max)
            x_min = int((xc - w / 2) * self.post_processor.width)
            x_max = int((xc + w / 2) * self.post_processor.width)
            y_min = int((yc - h / 2) * self.post_processor.height)
            y_max = int((yc + h / 2) * self.post_processor.height)

            # Generate a unique color for each object ID
            if obj_id == 0:
                # Car
                color = (0, 255, 0)  # Green
            elif obj_id == 1:
                # Pedestrian
                color = (255, 0, 255) # Purple
            elif obj_id == 2:
                # Truck
                color = (0, 0, 255) # Red
            
            # Draw bounding box with a thicker line
            cv2.rectangle(labeled_image, (x_min, y_min), (x_max, y_max), color, 1)  # Increase thickness

        # Ensure output directory exists
        os.makedirs(outf, exist_ok=True)
        
        # Save labeled image
        if name is not None:
            cv2.imwrite(os.path.join(outf, f"{name}.png"), labeled_image)
        else:
            cv2.imwrite(os.path.join(outf, f"label_example.png"), labeled_image)

    def visualize_point_cloud(self, points, object_stack, object_id_stack):
        """ 
        Displays a point cloud with 3D bounding boxes and prints class labels.

        :param points: (N, 3) NumPy array representing XYZ coordinates.
        :param object_stack: List of bounding boxes for detected objects (with class).
        :param object_id_stack: List of object IDs.
        """
        # Convert NumPy array to Open3D point cloud
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points[:, :3])

        # Get bounding boxes and class info
        detections, class_ids, centers = self.draw3D_detections(object_stack, object_id_stack, self.params['postprocess']['order'])

        # Optionally print class IDs and positions
        """
        for i, (cls_id, center) in enumerate(zip(class_ids, centers)):
            print(f"Object {i}: Class ID = {cls_id}, Center = {center}")
        """

        # Show point cloud and bounding boxes
        o3d.visualization.draw_geometries([pcd, *detections], window_name="Point Cloud with Detections")

    @staticmethod
    def draw3D_detections(object_stack, object_id_stack, order='hwl'):
        """
        Creates and returns Open3D bounding boxes for detected objects.
        Also returns class IDs and center positions to label boxes.

        :param object_stack: List of detected object bounding boxes (N, 8), 
                            where each bbox is (x, y, z, l, w, h, yaw, class_id) or with hwl order.
        :param object_id_stack: List of object IDs corresponding to the bounding boxes.
        :param order: Order format of bounding boxes ('hwl' or 'lwh').

        :return: List of Open3D OrientedBoundingBox objects, class IDs, and centers.
        """
        object_stack = np.vstack(object_stack)
        detection_boxes = []
        class_ids = []
        centers = []

        for i, obj in enumerate(object_stack):        
            if len(obj) != 8:
                raise ValueError(f"Bounding box at index {i} does not have 8 elements (x, y, z, l, w, h, yaw, class_id). Found: {len(obj)}")

            # Extract dimensions and center from the object
            if order == 'hwl':  
                x, y, z, h, w, l, yaw, class_id = obj
            elif order == 'lwh':  
                x, y, z, l, w, h, yaw, class_id = obj
            else:
                raise ValueError("Invalid order type! Use 'hwl' or 'lwh'.")

            obj_2d = obj[:7].reshape(1, -1)  # Exclude class_id for geometry

            # Get 3D corners
            corners = box_utils.boxes_to_corners_3d(obj_2d, order)

            # Create Open3D OrientedBoundingBox
            bbox = o3d.geometry.OrientedBoundingBox.create_from_points(
                o3d.utility.Vector3dVector(corners[0])
            )
            if class_id == 1:
                # Car
                bbox.color = (0, 1, 0) # Green
            elif class_id == 2:
                # Pedestrian
                bbox.color = (1, 0, 1) # Purple
            elif class_id == 3:
                # Truck
                bbox.color = (1, 0, 0) # Red

            detection_boxes.append(bbox)
            class_ids.append(int(class_id))
            centers.append([x, y, z])

        return detection_boxes, class_ids, centers
    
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

        # View front map and save
        self.pre_processor.view_map('front_positive', outf=os.path.join(outf, "front_positive/"), name=name)
        self.pre_processor.view_map('front_negative', outf=os.path.join(outf, "front_negative/"), name=name)

        # View side map and save
        self.pre_processor.view_map('side_positive', outf=os.path.join(outf, "side_positive/"), name=name)
        self.pre_processor.view_map('side_negative', outf=os.path.join(outf, "side_negative/"), name=name)
