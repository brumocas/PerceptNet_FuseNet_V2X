# -*- coding: utf-8 -*-
# Author: Bruno Costa <up202004966@fe.up.pt>

"""
Convert vertical feature maps to BEV
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import os


class ReProjection(nn.Module):
    def __init__(self, preprocess_params):
        self.params = preprocess_params
        self.height = self.params['args']['height']
        self.width = self.params['args']['width']
        self.image_size = (self.height, self.width)
        self.lidar_range = self.params['cav_lidar_range']  # Expecting (x_min, x_max, y_min, y_max, z_min, z_max)
        self.order = self.params['order']
        self.normalization_params = None
        self.aux_resol = self.params['aux_resolution']
        self.normalization_params = self.get_normalization_params()

    
    def forward(self, x):
        # Denormalize features
        denormalized_tensor = self.denormalize(x)
        front_view = denormalized_tensor[:, 0, ...] # shape: (B, W, H)
        back_view  = denormalized_tensor[:, 1, ...] # shape: (B, W, H)
        left_view  = denormalized_tensor[:, 2, ...] # shape: (B, W, H)
        right_view = denormalized_tensor[:, 3, ...] # shape: (B, W, H)

        if False:
            self.view_map(input = front_view[0], name='Front')
            self.view_map(input = back_view[0], name='Back')
            self.view_map(input = left_view[0], name='Left')
            self.view_map(input = right_view[0], name='Right')

        # Project each view to 3D
        points_3d = self.reconstruct_points_from_views_torch(front_view, back_view, left_view, right_view)
        print(points_3d)
        
        # Project Back to Bev
        height_max, height_mask = self.project_points_to_bev_map_batch(points_3d)

        # Normalize BEV
        bev_normalized = self.normalize_bev_batch(height_max, height_mask)
        print(bev_normalized.shape)

        if True:
            self.view_map(input = bev_normalized[0], name='BEV')


    def project_points_to_bev_map_batch(self, batch_points):
        """
        Projects a batch of point clouds to BEV maps using max height (torch).

        Args:
            batch_points (Union[torch.Tensor, List[Tensor]]): (B, N, 4) or list of (N, 4)

        Returns:
            height_max_maps: (B, H, W)
            height_max_masks: (B, H, W)
        """
        if isinstance(batch_points, list):
            batch_points = torch.stack(batch_points, dim=0)  # Convert list to tensor

        L1, W1, H1, L2, W2, H2 = self.lidar_range
        img_row, img_col = self.image_size

        device = batch_points.device
        B, N, _ = batch_points.shape

        range_x = L2 - L1
        range_y = W2 - W1
        scale_x = img_col / range_x
        scale_y = img_row / range_y

        # Initialize BEV maps and masks
        height_max_maps = torch.full((B, img_row, img_col), -float('inf'), device=device)
        height_max_masks = torch.zeros((B, img_row, img_col), dtype=torch.uint8, device=device)

        for b in range(B):
            points = batch_points[b]  # (N, 4)
            x, y, z = points[:, 0], points[:, 1], points[:, 2]

            # Convert to BEV coordinates
            u = ((x - L1) * scale_x).long()
            v = img_row - ((y - W1) * scale_y).long()

            # Valid indices
            valid = (u >= 0) & (u < img_col) & (v >= 0) & (v < img_row)
            u, v, z = u[valid], v[valid], z[valid]

            # Compute 1D linear indices
            lin_idx = v * img_col + u
            unique_idx, inverse_idx = torch.unique(lin_idx, return_inverse=True)

            # Group max per (v, u)
            max_z = torch.full((unique_idx.shape[0],), -float('inf'), device=device)
            max_z = max_z.scatter_reduce(0, inverse_idx, z, reduce='amax', include_self=True)

            rows = unique_idx // img_col
            cols = unique_idx % img_col
            height_max_maps[b][rows, cols] = max_z
            height_max_masks[b][rows, cols] = 1

        # Replace -inf with 0
        height_max_maps[height_max_maps == -float('inf')] = 0

        return height_max_maps, height_max_masks


    def reconstruct_points_from_views_torch(
        self, front_pos, front_neg, side_pos, side_neg
        ):
        """
        Reconstructs batched 3D point clouds from front/back/side maps using PyTorch.

        Args:
            front_pos, front_neg, side_pos, side_neg: (B, H, W) torch tensors

        Returns:
            torch.Tensor: (B, max_N, 3) tensor with 3D points (x, y, z) per batch,
                        padded with zeros to match the largest number of points.
        """
        device = front_pos.device
        _, _, H1, _, _, H2 = self.lidar_range
        img_row, img_col = self.image_size

        # Hardcoded do not change
        W1 = -25
        W2 =  25
        L1 = -25
        L2 = 25
        range_x = L2 - L1
        range_y = W2 - W1
        range_z = H2 - H1
        scale_x = img_row / range_x
        scale_y = img_col / range_y
        scale_z = self.aux_resol / range_z

        # Remove center padding
        pad_total = img_row - self.aux_resol
        pad_before = pad_total // 2
        pad_after = pad_total - pad_before

        def unpad(x):
            return x[:, pad_before:img_row - pad_after, :]

        front_pos = unpad(front_pos)
        front_neg = unpad(front_neg)
        side_pos  = unpad(side_pos)
        side_neg  = unpad(side_neg)

        def add_points(depth_map, axis, sign):
            B, H, W = depth_map.shape
            mask = depth_map != 0

            valid = mask.nonzero(as_tuple=False)  # [N, 3] = (b, v, u)
            b = valid[:, 0]
            v = valid[:, 1]
            u = valid[:, 2]
            d = depth_map[b, v, u].float()

            if axis == 'front':
                x = d * sign
                y = u.float() / scale_y + W1
                z = (self.aux_resol - v.float()) / scale_z + H1
            else:  # side
                y = d * sign
                x = u.float() / scale_x + L1
                z = (self.aux_resol - v.float()) / scale_z + H1

            pts = torch.stack([x, y, z], dim=-1)  # [N, 3]
            return b, pts

        # Collect and merge all points
        batch_ids = []
        points_all = []

        for view, axis, sign in [
            (front_pos, 'front', +1),
            (front_neg, 'front', -1),
            (side_pos,  'side',  +1),
            (side_neg,  'side',  -1)
        ]:
            b_ids, pts = add_points(view, axis, sign)
            batch_ids.append(b_ids)
            points_all.append(pts)

        all_batch_ids = torch.cat(batch_ids, dim=0)
        all_points = torch.cat(points_all, dim=0)

        B = front_pos.shape[0]
        batch_points = [all_points[all_batch_ids == b] for b in range(B)]

        # Determine max number of points
        max_points = max(p.shape[0] for p in batch_points)

        # Pad to same length
        padded_points = torch.stack([
            torch.cat([p, torch.zeros(max_points - p.shape[0], 3, device=p.device)], dim=0)
            for p in batch_points
        ], dim=0)  # shape: (B, max_N, 3)

        return padded_points
    

    def normalize_bev_batch(self, height_max_maps, height_max_masks):
        """
        Normalize a batch of height_max_maps with masks using min-max scaling (torch).

        Args:
            height_max_maps: torch.Tensor (B, H, W) of max height BEV maps
            height_max_masks: torch.Tensor (B, H, W) of occupancy masks (1 for valid)

        Returns:
            normalized_maps: torch.Tensor (B, H, W), normalized BEV maps [0,1]
        """
        if self.normalization_params is None:
            self.normalization_params = self.get_normalization_params()

        min_val = self.normalization_params['height_max']['min']
        max_val = self.normalization_params['height_max']['max']

        # Convert to tensors if needed
        device = height_max_maps.device
        min_val = torch.tensor(min_val, device=device, dtype=height_max_maps.dtype)
        max_val = torch.tensor(max_val, device=device, dtype=height_max_maps.dtype)

        # Normalize
        norm_data = (height_max_maps - min_val) / (max_val - min_val + 1e-8)
        norm_data = torch.clamp(norm_data, 0, 1)

        # Apply mask: only update valid cells, keep original where mask=0
        normalized_maps = torch.where(height_max_masks.bool(), norm_data, height_max_maps)

        return normalized_maps
    

    def denormalize(self, normalized_tensor):
        """
        Denormalize a (B, 4, W, H) tensor using stored min-max scaling parameters.

        Args:
            normalized_tensor (torch.Tensor): Normalized tensor of shape (B, 4, W, H)

        Returns:
            torch.Tensor: Denormalized tensor of same shape
        """
        import torch

        if self.normalization_params is None:
            self.normalization_params = self.get_normalization_params()

        denormalized = torch.zeros_like(normalized_tensor)

        index_to_alias = {
            0: 'front_positive',
            1: 'front_negative',
            2: 'side_positive',
            3: 'side_negative'
        }

        for i in range(4):  # Loop over channels
            alias = index_to_alias[i]
            min_val = self.normalization_params[alias]['min']
            max_val = self.normalization_params[alias]['max']

            # Denormalize channel i
            denormalized[:, i] = normalized_tensor[:, i] * (max_val - min_val) + min_val

        return denormalized

    
    def view_map(self, input, name='re_projection', outf='outf/reprojection/'):
        """
        Save FPV map perspectives
        
        Parameters:
        - map: (str) Desired map to visualize
        - outf: (str) Output folder
        - name: (str) Image save name
        """

        # Ensure output directory exists
        os.makedirs(outf, exist_ok=True)

        # Convert tensor to numpy
        input_numpy = input.detach().cpu().numpy()
        #rint(np.max(input_numpy))
        #print(np.min(input_numpy))
        input_numpy = (input_numpy * 255).astype(np.uint8)

        # Apply gradient and save
        input_normalized_gradient_map = self.apply_gradient_map(input_numpy)
        filename = f'{outf}/{name}.png'
        cv2.imwrite(filename, input_normalized_gradient_map)


    def get_normalization_params(self):
        """
        Compute min and max normalization parameters for each dataset feature
        
        Returns:
        dict: Dictionary with normalization parameters (min, max) for each feature
        """

        # TODO: Hardcoded values - Should be computed dynamically for your dataset

        L1, W1, H1, L2, W2, H2 = self.params["cav_lidar_range"]

        return {
                # Normalization params for distance
                "height_max": {"min": H1, "max": H2}, 
                "height_std": {"min": 0.0, "max": (H2 - H1)/2},
                "front_positive": {"min": 0.0, "max": L2},
                "front_negative": {"min": 0.0, "max": -L1}, 
                "side_positive": {"min": 0.0, "max": W2},
                "side_negative": {"min": 0.0, "max": -W1}
        }
    

    @staticmethod
    def apply_gradient_map(map_data):
        """
        Create a colormap for gradient (using OpenCV's COLORMAP_JET which gives a blue to red gradient)

        Returns:
        gradient_map: (w, h) gradient map array from 0 to 255 
        """

        # Ensure the map is in the range [0, 255]
        map_normalized = np.clip(map_data, 0, 255).astype(np.uint8)
        
        # The 'JET' colormap ranges from blue (low values) to red (high values)
        color_map = cv2.COLORMAP_JET
        gradient_map = cv2.applyColorMap(map_normalized, color_map)

        return gradient_map

        





