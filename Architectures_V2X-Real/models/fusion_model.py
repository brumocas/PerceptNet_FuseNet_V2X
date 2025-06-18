import torch
import torch.nn as nn
import torch.nn.functional as F
from models.utils.reprojection_block import ReProjection
import segmentation_models_pytorch as smp
from models.utils.sparse_extractor_block import SparseFeatureExtractor

class FusionModel(nn.Module):
    def __init__(self, preprocess_params):
        super(FusionModel, self).__init__()
        self.preprocess_params = preprocess_params
        """ 
        # First Implementation
        # Feature Extractor
        self.feature_extractor = FeatureExtractor(in_channels=4)
        """
        """
        self.u_net =  smp.Unet(
            encoder_name="mobilenet_v2",
            encoder_weights="imagenet",
            in_channels=1,
            classes=1, # This sets up the default segmentation_head
            activation=None, # Set activation to None if you want raw logits from the head, or it doesn't matter if you remove it.
            encoder_depth=5,
            decoder_channels=(64, 32, 16, 8, 1), # Smaller decoder channels
            decoder_interpolation='nearest-exact'
        )
        self.u_net.segmentation_head = nn.Identity()

        # Single Feature Extractors
        #self.extractor = self.u_net
        """
        
        """
        self.f_u_net =  smp.Unet(
            encoder_name="mobilenet_v2",
            encoder_weights="imagenet",
            in_channels=1,
            classes=1, # This sets up the default segmentation_head
            activation=None, # Set activation to None if you want raw logits from the head, or it doesn't matter if you remove it.
            encoder_depth=5,
            decoder_channels=(64, 32, 16, 8, 1), # Smaller decoder channels
            decoder_interpolation='nearest-exact'
        )
        self.f_u_net.segmentation_head = nn.Identity()


        self.b_u_net =  smp.Unet(
            encoder_name="mobilenet_v2",
            encoder_weights="imagenet",
            in_channels=1,
            classes=1, # This sets up the default segmentation_head
            activation=None, # Set activation to None if you want raw logits from the head, or it doesn't matter if you remove it.
            encoder_depth=5,
            decoder_channels=(64, 32, 16, 8, 1), # Smaller decoder channels
            decoder_interpolation='nearest-exact'
        )
        self.b_u_net.segmentation_head = nn.Identity()


        self.l_u_net =  smp.Unet(
            encoder_name="mobilenet_v2",
            encoder_weights="imagenet",
            in_channels=1,
            classes=1, # This sets up the default segmentation_head
            activation=None, # Set activation to None if you want raw logits from the head, or it doesn't matter if you remove it.
            encoder_depth=5,
            decoder_channels=(64, 32, 16, 8, 1), # Smaller decoder channels
            decoder_interpolation='nearest-exact'
        )
        self.l_u_net.segmentation_head = nn.Identity()


        self.r_u_net =  smp.Unet(
            encoder_name="mobilenet_v2",
            encoder_weights="imagenet",
            in_channels=1,
            classes=1, # This sets up the default segmentation_head
            activation=None, # Set activation to None if you want raw logits from the head, or it doesn't matter if you remove it.
            encoder_depth=5,
            decoder_channels=(64, 32, 16, 8, 1), # Smaller decoder channels
            decoder_interpolation='nearest-exact'
        )
        self.r_u_net.segmentation_head = nn.Identity()
        """
        # Single Feature Extractors
        self.extractor = SparseFeatureExtractor(num_features=1, kernel_size=3)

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
        x_front_features = self.extractor(x_front)
        x_back_features = self.extractor(x_back)
        x_left_features = self.extractor(x_left)
        x_right_features = self.extractor(x_right)
        # Extract features
        #x_front_features = self.f_u_net(x_front)
        #x_back_features = self.b_u_net(x_back)
        #x_left_features = self.l_u_net(x_left)
        #x_right_features = self.r_u_net(x_right)

        # Concat vertical features
        x_views_features = torch.cat((x_front_features, x_back_features, x_left_features, x_right_features), dim=1)

        # Reproject vertical views
        x_bev_reproj = self.reprojection(x_views, x_views_features).unsqueeze(1)

        # Concat features
        x = torch.cat((x_bev, x_bev_reproj), dim=1)
        return x