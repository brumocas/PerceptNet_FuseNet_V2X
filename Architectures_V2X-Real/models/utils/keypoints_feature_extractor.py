import torch
import torch.nn as nn
import cv2
import numpy as np

class SingleFeatureExtractor(nn.Module):
    def __init__(self, max_keypoints=500, patch_size=20):
        super(SingleFeatureExtractor, self).__init__()
        self.max_keypoints = max_keypoints
        self.patch_size = patch_size  # should be odd, e.g., 3, 5

    def forward(self, x):

        B, C, H, W = x.shape
        assert C == 1, "Only single-channel input supported."

        output = torch.zeros_like(x)

        half = self.patch_size // 2

        for i in range(B):
            img_tensor = x[i, 0]
            img_np = img_tensor.cpu().numpy()

            # Normalize to 0-255 uint8 for ORB
            img_8bit = cv2.normalize(img_np, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

            # ORB detection
            orb = cv2.ORB_create(nfeatures=self.max_keypoints)
            keypoints = orb.detect(img_8bit, None)

            coords = np.array([kp.pt for kp in keypoints], dtype=np.float32)
            coords = np.round(coords).astype(int)

            mask = torch.zeros((H, W), dtype=torch.bool)

            for (xk, yk) in coords:
                xk = np.clip(xk, 0, W - 1)
                yk = np.clip(yk, 0, H - 1)

                x_start = max(0, xk - half)
                x_end   = min(W, xk + half + 1)
                y_start = max(0, yk - half)
                y_end   = min(H, yk + half + 1)

                mask[y_start:y_end, x_start:x_end] = True

            # Apply mask
            output[i, 0] = img_tensor * mask.to(x.device)

        output = x
        return output