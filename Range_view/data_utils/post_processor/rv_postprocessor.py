# -*- coding: utf-8 -*-
# Author: Bruno Costa <up202004966@fe.up.pt>

"""
Template for Bounding Box Generator
"""

import numpy as np
import torch

from utils import box_utils
import cv2
from utils.pcd_utils import *
from data_utils.post_processor.base_postprocessor import \
    BasePostprocessor

class RVPostprocessor(BasePostprocessor):
    def __init__(self, postprocessor_params, train):
        super(RVPostprocessor, self).__init__(postprocessor_params, train)

