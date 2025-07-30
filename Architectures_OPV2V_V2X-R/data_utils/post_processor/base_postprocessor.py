# -*- coding: utf-8 -*-
# Author: Runsheng Xu <rxx3386@ucla.edu>
# License: TDG-Attribution-NonCommercial-NoDistrib

"""
Template for Bounding Box Generator
"""

import numpy as np
import torch

from utils import box_utils


class BasePostprocessor(object):
    """
    Template for Bounding Box generator.

    Parameters
    ----------
    post_process_params : dict
        The dictionary containing all post processor parameters.
    train : bool
        Indicate train or test mode.
    """

    def __init__(self, postprocessor_params, train=True):
        self.params = postprocessor_params
        self.train = train

    def generate_anchor_box(self):
        # needs to be overloaded
        return None

    def generate_label(self, *argv):
        # needs to be overloaded
        return None

    def generate_object_center(self,
                               cav_contents,
                               reference_lidar_pose):
        """
        Retrieve all objects in a format of (n, 7), where 7 represents
        x, y, z, l, w, h, yaw or x, y, z, h, w, l, yaw.

        Parameters
        ----------
        cav_contents : list
            List of dictionary, save all cavs' information.

        reference_lidar_pose : list
            The final target lidar pose with length 6.

        Returns
        -------
        object_np : np.ndarray
            Shape is (max_num, 7).
        mask : np.ndarray
            Shape is (max_num,).
        object_ids : list
            Length is number of bbx in current sample.
        """

        GT_RANGE =  self.params['cav_lidar_range']
        filter_range = GT_RANGE
        output_dict = {}
        
        box_utils.project_world_objects(cav_contents['params']['vehicles'],
                                        output_dict,
                                        reference_lidar_pose,
                                        filter_range,
                                        self.params['order'])

        object_np = np.zeros((self.params['max_num'], 7))
        mask = np.zeros(self.params['max_num'])
        object_ids = []

        for i, (object_id, object_bbx) in enumerate(output_dict.items()):
            object_np[i] = object_bbx[0, :]
            mask[i] = 1
            object_ids.append(object_id)

        return object_np, mask, object_ids
