# -*- coding: utf-8 -*-
# Author: Bruno Costa <up202004966@fe.up.pt>

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.utils.reprojection_block import ReProjection
from models.utils.sparse_extractor_block import SparseFeatureExtractor

class FusionModel(nn.Module):
    def __init__(self, preprocess_params):
        super(FusionModel, self).__init__()
        self.preprocess_params = preprocess_params

        # Single Feature Extractors
        self.extractor = SparseFeatureExtractor(num_features=1, kernel_size=3)

        # Load reprojection params
        self.preprocess_params = preprocess_params

        # Re-Projection BEV Block
        self.reprojection = ReProjection(preprocess_params=self.preprocess_params, visualize=True)
        
        
    def forward(self, x):
        # x: [B, C=6, H, W] => [bev_max, bev_std, front, back, right, left]

        # Divide individual parts
        x_bev = x[:, :2, :, :]   
        x_front = x[:, 2:3, :, :]  
        x_back = x[:, 3:4, :, :]  
        x_left = x[:, 4:5, :, :] 
        x_right = x[:, 5:6, :, :] 

        # Concat original views
        x_views = torch.cat((x_front, x_back, x_left, x_right), dim=1)

        # Extract features
        x_front_features = self.extractor(x_front)
        x_back_features = self.extractor(x_back)
        x_left_features = self.extractor(x_left)
        x_right_features = self.extractor(x_right)
        
        # Concat vertical features
        x_views_features = torch.cat((x_front_features, x_back_features, x_left_features, x_right_features), dim=1)

        # Reproject vertical views
        x_bev_reproj = self.reprojection(x_views, x_views_features).unsqueeze(1)

        # Concat features
        x = torch.cat((x_bev, x_bev_reproj), dim=1)
        return x