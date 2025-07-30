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
        # Separate in each component
        front_view = denormalized_tensor[:, 0, ...] # shape: (B, W, H)
        back_view  = denormalized_tensor[:, 1, ...] # shape: (B, W, H)
        left_view  = denormalized_tensor[:, 2, ...] # shape: (B, W, H)
        right_view = denormalized_tensor[:, 3, ...] # shape: (B, W, H)
        front_view_features = x_views_features[:, 0, ...] # shape: (B, W, H)
        back_view_features  = x_views_features[:, 1, ...] # shape: (B, W, H)
        left_view_features  = x_views_features[:, 2, ...] # shape: (B, W, H)
        right_view_features = x_views_features[:, 3, ...] # shape: (B, W, H)

        if self.visualize:
            self.view_map(input = x_views_features[:, 0, ...][0], name='Front', outf='outf/reprojection/front/')
            self.view_map(input = x_views_features[:, 1, ...][0], name='Back',  outf='outf/reprojection/back/')
            self.view_map(input = x_views_features[:, 2, ...][0], name='Left',  outf='outf/reprojection/left/')
            self.view_map(input = x_views_features[:, 3, ...][0], name='Right', outf='outf/reprojection/right/')

        # Project each view to 3D
        points_3d = self.reconstruct_points_from_views_torch(front_view, front_view_features, back_view, back_view_features, left_view, left_view_features, right_view, right_view_features)
        
        # Project 3D to Bev
        height_max, height_mask = self.project_points_to_bev_map_batch(points_3d, mode='avg_feature')

        # Normalize BEV
        bev_normalized = self.normalize_bev_batch(height_max, height_mask)

        # View computed        
        if self.visualize:
            self.view_map(input = bev_normalized[0], name='BEV',  outf='outf/reprojection/bev/')

        return bev_normalized

    def reconstruct_points_from_views_torch(
        self, front_pos, front_feat, back_pos, back_feat,
        left_pos, left_feat, right_pos, right_feat
        ):
        """
        Reconstructs 3D points (x, y, z, f) from multi-view depth & feature maps.

        Returns:
            torch.Tensor: (B, max_N, 4)
        """
        device = front_pos.device
        _, _, H1, _, _, H2 = self.lidar_range
        img_row, img_col = self.image_size

        # Geometry constants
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

        def unpad(x): return x[:, pad_before:img_row - pad_after, :]

        # Unpad inputs
        front_pos, front_feat = unpad(front_pos), unpad(front_feat)
        back_pos,  back_feat  = unpad(back_pos),  unpad(back_feat)
        left_pos,  left_feat  = unpad(left_pos),  unpad(left_feat)
        right_pos, right_feat = unpad(right_pos), unpad(right_feat)

        # Prepare all views
        depth_maps = [front_pos, back_pos, left_pos, right_pos]
        feat_maps  = [front_feat, back_feat, left_feat, right_feat]
        axis_types = ['front', 'front', 'side', 'side']
        signs      = [1, -1, 1, -1]

        # Collect all valid points
        all_points = []
        all_batch_ids = []

        for depth_map, feat_map, axis, sign in zip(depth_maps, feat_maps, axis_types, signs):
            B, H, W = depth_map.shape
            mask = depth_map != 0

            # Get all valid indices
            valid_idx = mask.nonzero(as_tuple=False)
            b = valid_idx[:, 0]
            v = valid_idx[:, 1]
            u = valid_idx[:, 2]

            d = depth_map[b, v, u].float()
            f = feat_map[b, v, u].float()

            if axis == 'front':
                x = d * sign
                y = u.float() / scale_y + W1
                z = (self.aux_resol - v.float()) / scale_z + H1
            else:
                y = d * sign
                x = u.float() / scale_x + L1
                z = (self.aux_resol - v.float()) / scale_z + H1

            pts = torch.stack((x, y, z, f), dim=-1)
            all_points.append(pts)
            all_batch_ids.append(b)

        # Combine everything
        all_points = torch.cat(all_points, dim=0)        # (N, 4)
        all_batch_ids = torch.cat(all_batch_ids, dim=0)  # (N,)

        B = front_pos.shape[0]
        counts = torch.bincount(all_batch_ids, minlength=B)  # (B,)
        max_N = counts.max().item()

        # Generate flat indices to scatter points into padded tensor
        offsets = torch.zeros_like(counts)
        offsets[1:] = counts.cumsum(dim=0)[:-1]
        indices = torch.zeros_like(all_batch_ids)
        indices = torch.zeros_like(all_batch_ids)
        indices.scatter_add_(0, all_batch_ids, torch.ones_like(indices))

        # Build gather index per point (per batch slot)
        sorted_ids = all_batch_ids.argsort()
        sorted_batch = all_batch_ids[sorted_ids]
        sorted_points = all_points[sorted_ids]

        # Create a tensor (B, max_N, 4) and fill via indexing
        padded = torch.zeros((B, max_N, 4), device=device)
        batch_counts = torch.zeros(B, dtype=torch.long, device=device)

        # Compute flat indices
        flat_indices = torch.arange(sorted_ids.shape[0], device=device)
        batch_offsets = torch.zeros(B, device=device, dtype=torch.long)
        batch_offsets[1:] = counts.cumsum(0)[:-1]

        rel_indices = flat_indices - batch_offsets[sorted_batch]

        # Use advanced indexing to scatter
        padded[sorted_batch, rel_indices] = sorted_points

        return padded


    def project_points_to_bev_map_batch(self, batch_points, mode='max_feature'):
        """
        Projects 3D points with features into BEV using either:
            - feature at max feature value per BEV cell
            - average feature per BEV cell

        Args:
            batch_points (Tensor): (B, N, 4) with (x, y, z, feature)
            mode (str): 'max_feature' or 'avg_feature'

        Returns:
            bev_map (Tensor): (B, H, W) Feature BEV map
            mask (Tensor): (B, H, W) Occupancy mask (uint8)
        """
        L1, W1, H1, L2, W2, H2 = self.lidar_range
        img_row, img_col = self.image_size

        device = batch_points.device
        B, N, _ = batch_points.shape

        range_x = L2 - L1
        range_y = W2 - W1
        scale_x = img_col / range_x
        scale_y = img_row / range_y

        # Extract coordinates and features
        x, y, z, f = batch_points[..., 0], batch_points[..., 1], batch_points[..., 2], batch_points[..., 3]

        # Convert to BEV grid coordinates
        u = ((x - L1) * scale_x).long()
        v = img_row - ((y - W1) * scale_y).long()

        # Filter valid points inside BEV boundaries
        valid = (u >= 0) & (u < img_col) & (v >= 0) & (v < img_row)
        u, v, z, f = u[valid], v[valid], z[valid], f[valid]
        b = valid.nonzero(as_tuple=False)[:, 0]

        # Flatten indices for (batch, row, col)
        lin_idx = b * (img_row * img_col) + v * img_col + u

        # Prepare flat BEV map and mask
        bev_flat = torch.zeros(B * img_row * img_col, device=device)
        mask_flat = torch.zeros_like(bev_flat, dtype=torch.bool)

        if mode == 'max_feature':
            # Sort features descending so max features come first
            sort_f, sort_idx = f.sort(descending=True)
            lin_idx = lin_idx[sort_idx]
            f = sort_f

            # Workaround for torch.unique to find first occurrence:
            # After sorting, identical lin_idx values are grouped,
            # so the first occurrence per lin_idx is the first time it appears in sorted lin_idx.
            # Create a mask where True means the lin_idx is different from previous element
            unique_mask = torch.ones_like(lin_idx, dtype=torch.bool)
            unique_mask[1:] = lin_idx[1:] != lin_idx[:-1]

            # Select only first occurrence indices
            selected_lin_idx = lin_idx[unique_mask]
            selected_f = f[unique_mask]

            # Assign max feature per cell
            bev_flat[selected_lin_idx] = selected_f
            mask_flat[selected_lin_idx] = True

        elif mode == 'avg_feature':
            # Sum features and count points per cell
            sum_f = torch.zeros_like(bev_flat)
            count = torch.zeros_like(bev_flat)

            sum_f.scatter_add_(0, lin_idx, f)
            count.scatter_add_(0, lin_idx, torch.ones_like(f))

            avg_f = sum_f / (count + 1e-6)  # Avoid div by zero
            nonzero_mask = count > 0

            bev_flat[nonzero_mask] = avg_f[nonzero_mask]
            mask_flat[nonzero_mask] = True

        else:
            raise ValueError(f"Invalid mode: {mode}")

        # Reshape flat BEV map and mask back to (B, H, W)
        bev_map = bev_flat.view(B, img_row, img_col)
        mask = mask_flat.view(B, img_row, img_col).to(dtype=torch.uint8)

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
        # Generate a unique filename if file exists
        base_filename = os.path.join(outf, f'{name}.png')
        filename = base_filename
        idx = 1
        while os.path.exists(filename):
            filename = os.path.join(outf, f'{name}_{idx}.png')
            idx += 1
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



