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
    def __init__(self, preprocess_params, visualize=False):
        super(ReProjection, self).__init__() 
        self.params = preprocess_params
        self.height = self.params['args']['height']
        self.width = self.params['args']['width']
        self.image_size = (self.height, self.width)
        self.lidar_range = self.params['cav_lidar_range']  # Expecting (x_min, x_max, y_min, y_max, z_min, z_max)
        self.order = self.params['order']
        self.normalization_params = None
        self.aux_resol = self.params['aux_resolution']
        self.normalization_params = self.get_normalization_params()
        self.visualize = visualize

    
    def forward(self, x_views, x_views_features):
        # Denormalize features
        denormalized_tensor = self.denormalize(x_views)
        front_view = denormalized_tensor[:, 0, ...] # shape: (B, W, H)
        back_view  = denormalized_tensor[:, 1, ...] # shape: (B, W, H)
        left_view  = denormalized_tensor[:, 2, ...] # shape: (B, W, H)
        right_view = denormalized_tensor[:, 3, ...] # shape: (B, W, H)
        front_view_features = x_views_features[:, 0, ...] # shape: (B, W, H)
        back_view_features  = x_views_features[:, 1, ...] # shape: (B, W, H)
        left_view_features  = x_views_features[:, 2, ...] # shape: (B, W, H)
        right_view_features = x_views_features[:, 3, ...] # shape: (B, W, H)

        if self.visualize:
            self.view_map(input = x_views_features[:, 0, ...][0], name='Front')
            self.view_map(input = x_views_features[:, 1, ...][0], name='Back')
            self.view_map(input = x_views_features[:, 2, ...][0], name='Left')
            self.view_map(input = x_views_features[:, 3, ...][0], name='Right')

        # Project each view to 3D
        points_3d = self.reconstruct_points_from_views_torch(front_view, front_view_features, back_view, back_view_features, left_view, left_view_features, right_view, right_view_features)
        # Project Back to Bev
        height_max, height_mask = self.project_points_to_bev_map_batch(points_3d, mode='max_height_feature')

        # Normalize BEV
        bev_normalized = self.normalize_bev_batch(height_max, height_mask)
        
        if self.visualize:
            self.view_map(input = bev_normalized[0], name='BEV')

        return bev_normalized
    

    def reconstruct_points_from_views_torch(
        self, front_pos, front_feat, back_pos, back_feat,
        left_pos, left_feat, right_pos, right_feat
        ):
        """
        Args:
            *_pos: (B, H, W) depth maps
            *_feat: (B, H, W) feature maps

        Returns:
            torch.Tensor: (B, max_N, 4), where 4 = (x, y, z, f)
        """
        device = front_pos.device
        _, _, H1, _, _, H2 = self.lidar_range
        img_row, img_col = self.image_size

        # Fixed view geometry
        W1, W2 = -25, 25
        L1, L2 = -25, 25
        range_x = L2 - L1
        range_y = W2 - W1
        range_z = H2 - H1
        scale_x = img_row / range_x
        scale_y = img_col / range_y
        scale_z = self.aux_resol / range_z

        pad_total = img_row - self.aux_resol
        pad_before = pad_total // 2
        pad_after = pad_total - pad_before

        def unpad(x):
            return x[:, pad_before:img_row - pad_after, :]

        # Unpad all
        front_pos, front_feat = unpad(front_pos), unpad(front_feat)
        back_pos,  back_feat  = unpad(back_pos),  unpad(back_feat)
        left_pos,  left_feat  = unpad(left_pos),  unpad(left_feat)
        right_pos, right_feat = unpad(right_pos), unpad(right_feat)

        def add_points_with_features(depth_map, feat_map, axis, sign):
            B, H, W = depth_map.shape
            mask = depth_map != 0

            valid = mask.nonzero(as_tuple=False)  # [N, 3] = (b, v, u)
            b = valid[:, 0]
            v = valid[:, 1]
            u = valid[:, 2]
            d = depth_map[b, v, u].float()
            f = feat_map[b, v, u].float()  # feature value at (v, u)

            if axis == 'front':
                x = d * sign
                y = u.float() / scale_y + W1
                z = (self.aux_resol - v.float()) / scale_z + H1
            else:
                y = d * sign
                x = u.float() / scale_x + L1
                z = (self.aux_resol - v.float()) / scale_z + H1

            pts = torch.stack([x, y, z, f], dim=-1)  # [N, 4]
            return b, pts

        batch_ids = []
        all_points = []

        for view_pos, view_feat, axis, sign in [
            (front_pos, front_feat, 'front', +1),
            (back_pos,  back_feat,  'front', -1),
            (left_pos,  left_feat,  'side',  +1),
            (right_pos, right_feat, 'side',  -1),
        ]:
            b_ids, pts = add_points_with_features(view_pos, view_feat, axis, sign)
            batch_ids.append(b_ids)
            all_points.append(pts)

        all_batch_ids = torch.cat(batch_ids, dim=0)
        all_points = torch.cat(all_points, dim=0)

        B = front_pos.shape[0]
        batch_points = [all_points[all_batch_ids == b] for b in range(B)]
        max_points = max(p.shape[0] for p in batch_points)

        padded_points = torch.stack([
            torch.cat([p, torch.zeros(max_points - p.shape[0], 4, device=p.device)], dim=0)
            for p in batch_points
        ], dim=0)  # shape: (B, max_N, 4)

        return padded_points

    
    def project_points_to_bev_map_batch(self, batch_points, mode='max_height_feature'):
        """
        Projects 3D points with features into BEV using either:
            - feature at max height
            - average feature per cell

        Args:
            batch_points (Tensor): (B, N, 4) tensor with (x, y, z, feature)
            mode (str): 'max_height_feature' or 'avg_feature'

        Returns:
            bev_map (B, H, W): Feature BEV
            mask (B, H, W): Occupancy mask
        """
        L1, W1, H1, L2, W2, H2 = self.lidar_range
        img_row, img_col = self.image_size

        device = batch_points.device
        B, N, _ = batch_points.shape

        range_x = L2 - L1
        range_y = W2 - W1
        scale_x = img_col / range_x
        scale_y = img_row / range_y

        # Init output maps
        bev_map = torch.zeros((B, img_row, img_col), dtype=torch.float32, device=device)
        mask = torch.zeros((B, img_row, img_col), dtype=torch.uint8, device=device)

        for b in range(B):
            points = batch_points[b]  # (N, 4)
            x, y, z, f = points[:, 0], points[:, 1], points[:, 2], points[:, 3]

            u = ((x - L1) * scale_x).long()
            v = img_row - ((y - W1) * scale_y).long()

            valid = (u >= 0) & (u < img_col) & (v >= 0) & (v < img_row)
            u, v, z, f = u[valid], v[valid], z[valid], f[valid]

            lin_idx = v * img_col + u
            unique_idx, inverse_idx = torch.unique(lin_idx, return_inverse=True)

            rows = unique_idx // img_col
            cols = unique_idx % img_col

            if mode == 'max_height_feature':
                # Max z and corresponding f per cell
                max_z = torch.full((unique_idx.shape[0],), -float('inf'), device=device)
                max_f = torch.full((unique_idx.shape[0],), 0.0, device=device)

                for i in range(z.shape[0]):
                    idx = inverse_idx[i]
                    if z[i] > max_z[idx]:
                        max_z[idx] = z[i]
                        max_f[idx] = f[i]

                bev_map[b][rows, cols] = max_f
                mask[b][rows, cols] = 1

            elif mode == 'avg_feature':
                sum_f = torch.zeros_like(unique_idx, dtype=torch.float32)
                count = torch.zeros_like(unique_idx, dtype=torch.float32)

                sum_f = sum_f.scatter_add(0, inverse_idx, f)
                count = count.scatter_add(0, inverse_idx, torch.ones_like(f))

                avg_f = sum_f / (count + 1e-6)
                bev_map[b][rows, cols] = avg_f
                mask[b][rows, cols] = 1

            else:
                raise ValueError(f"Invalid mode: {mode}")

        return bev_map, mask
    

    def normalize_bev_batch(self, height_max_maps, height_max_masks):
        """
        Normalize a batch of height_max_maps with masks using min-max scaling.

        Args:
            height_max_maps: torch.Tensor (B, H, W) - BEV maps with max height values
            height_max_masks: torch.Tensor (B, H, W) - occupancy masks (1 = valid, 0 = ignore)

        Returns:
            normalized_maps: torch.Tensor (B, H, W) - normalized maps in [0, 1]
        """
        B, H, W = height_max_maps.shape
        normalized_maps = torch.empty_like(height_max_maps)

        for i in range(B):
            map_i = height_max_maps[i]
            mask_i = height_max_masks[i].bool()

            if mask_i.sum() == 0:
                # If no valid data, skip normalization
                normalized_maps[i] = map_i
                continue

            valid_vals = map_i[mask_i]
            min_val = valid_vals.min()
            max_val = valid_vals.max()

            # Normalize only valid areas
            norm = (map_i - min_val) / (max_val - min_val + 1e-8)
            norm = torch.clamp(norm, 0, 1)

            # Only update valid pixels; keep others as-is
            normalized_maps[i] = torch.where(mask_i, norm, map_i)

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
        # Map data to 255
        map_data = (map_data * 255).astype(np.uint8)

        # Ensure the map is in the range [0, 255]
        map_normalized = np.clip(map_data, 0, 255).astype(np.uint8)
        
        # The 'JET' colormap ranges from blue (low values) to red (high values)
        color_map = cv2.COLORMAP_JET
        gradient_map = cv2.applyColorMap(map_normalized, color_map)

        return gradient_map



