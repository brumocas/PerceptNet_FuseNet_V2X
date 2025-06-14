import torch
import torch.nn as nn
import torch.nn.functional as F
from models.utils.reprojection_block import ReProjection
import segmentation_models_pytorch as smp

class FusionModel(nn.Module):
    def __init__(self, preprocess_params):
        super(FusionModel, self).__init__()
        self.preprocess_params = preprocess_params
        """ 
        # First Implementation
        # Feature Extractor
        self.feature_extractor = FeatureExtractor(in_channels=4)
        """

        u_net_f =  smp.Unet(
            encoder_name="mobilenet_v2",
            encoder_weights="imagenet",
            in_channels=1,
            classes=1, # This sets up the default segmentation_head
            activation=None, # Set activation to None if you want raw logits from the head, or it doesn't matter if you remove it.
            encoder_depth=4,
            decoder_channels=(64, 32, 16, 8), # Smaller decoder channels
            decoder_interpolation='nearest-exact'
        )
        u_net_f.segmentation_head = nn.Identity()

        u_net_b =  smp.Unet(
            encoder_name="mobilenet_v2",
            encoder_weights="imagenet",
            in_channels=1,
            classes=1, # This sets up the default segmentation_head
            activation=None, # Set activation to None if you want raw logits from the head, or it doesn't matter if you remove it.
            encoder_depth=4,
            decoder_channels=(64, 32, 16, 8), # Smaller decoder channels
            decoder_interpolation='nearest-exact'
        )
        u_net_b.segmentation_head = nn.Identity()

        u_net_l =  smp.Unet(
            encoder_name="mobilenet_v2",
            encoder_weights="imagenet",
            in_channels=1,
            classes=1, # This sets up the default segmentation_head
            activation=None, # Set activation to None if you want raw logits from the head, or it doesn't matter if you remove it.
            encoder_depth=4,
            decoder_channels=(64, 32, 16, 8), # Smaller decoder channels
            decoder_interpolation='nearest-exact'
        )
        u_net_l.segmentation_head = nn.Identity()

        u_net_r =  smp.Unet(
            encoder_name="mobilenet_v2",
            encoder_weights="imagenet",
            in_channels=1,
            classes=1, # This sets up the default segmentation_head
            activation=None, # Set activation to None if you want raw logits from the head, or it doesn't matter if you remove it.
            encoder_depth=4,
            decoder_channels=(64, 32, 16, 8), # Smaller decoder channels
            decoder_interpolation='nearest-exact'
        )
        u_net_r.segmentation_head = nn.Identity()

        # Single Feature Extractors
        self.front_extractor = u_net_f
        self.back_extractor = u_net_b
        self.left_extractor = u_net_l
        self.right_extractor = u_net_r

        # Load reprojection params
        self.preprocess_params = preprocess_params

        # Single Feature Extractors
        self.front_extractor = u_net_f
        self.back_extractor = u_net_b
        self.left_extractor = u_net_l
        self.right_extractor = u_net_r

        # Load reprojection params
        self.preprocess_params = preprocess_params

        # Re-Projection BEV Block
        self.reprojection = ReProjection(preprocess_params=self.preprocess_params, visualize=False)
        
        
    def forward(self, x):
        # x: [B, C=6, H, W] => [bev_max, bev_std, front, back, right, left]
        """
        # First Implementation
        # Extract individual parts
        x_bev = x[:, :2, :, :]              # Channels 0–1: BEV inputs
        x_views = x[:, 2:6, :, :]      # Channels 2–5: Front & Back Right & Left

        # Extract features
        x_features_views = self.feature_extractor(x_views)

        # Concatenate: BEV + front/back + right/left → [B, 6, H, W]
        x_combined = torch.cat((x_bev, x_features_views), dim=1)
        """

        # Divide individual parts
        x_bev = x[:, :2, :, :]   
        x_front = x[:, 2:3, :, :]  
        x_back = x[:, 3:4, :, :]  
        x_left = x[:, 4:5, :, :] 
        x_right = x[:, 5:6, :, :] 

        # Concat original views
        x_views = torch.cat((x_front, x_back, x_left, x_right), dim=1)

        # Extract features
        x_front_features = self.front_extractor(x_front)
        x_back_features = self.back_extractor(x_back)
        x_left_features = self.left_extractor(x_left)
        x_right_features = self.right_extractor(x_right)

        # Concat vertical features
        x_views_features = torch.cat((x_front_features, x_back_features, x_left_features, x_right_features), dim=1)

        # Reproject vertical views
        x_bev_reproj = self.reprojection(x_views, x_views_features).unsqueeze(1)

        # Concat features
        x = torch.cat((x_bev, x_bev_reproj), dim=1)
        return x