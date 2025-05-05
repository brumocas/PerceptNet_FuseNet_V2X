import numpy as np
import cv2

class BEVReprojectionBlock:
    """
    A block that performs BEV reprojection from front, back, left, and right views into a top-down BEV map.
    Input shape: (B, 4, W, H) where 4 = [Front, Back, Right, Left]
    Output: (B, H_out, W_out) BEV map per sample
    """

    def __init__(self,):
        pass

    def forward(self, x):
        """
        Args:
            x (np.ndarray): input tensor of shape (B, 4, W, H)

        Returns:
            np.ndarray: BEV map of shape (B, H_out, W_out)
        """
        B, V, W, H = x.shape
        H_out, W_out = self.output_size

        bev_maps = []

        for b in range(B):
            bev_map = np.zeros((H_out, W_out), dtype=np.float32)

            # Extract views
            front = x[b, 0]
            back = x[b, 1]
            right = x[b, 2]
            left = x[b, 3]

            # Resize views to their corresponding zones in BEV map
            front_resized = cv2.resize(front, (W_out, H_out // 2))
            back_resized = cv2.resize(back, (W_out, H_out // 2))
            right_resized = cv2.resize(right, (W_out // 2, H_out))
            left_resized = cv2.resize(left, (W_out // 2, H_out))

            # Place each view in the BEV map
            bev_map[H_out//2:, :] = np.flipud(front_resized)            # Front (y > 0)
            bev_map[:H_out//2, :] = back_resized                        # Back (y < 0)
            bev_map[:, :W_out//2] = np.maximum(bev_map[:, :W_out//2],
                                               np.fliplr(left_resized))  # Left (x < 0)
            bev_map[:, W_out//2:] = np.maximum(bev_map[:, W_out//2:],
                                               right_resized)           # Right (x > 0)

            bev_maps.append(bev_map)

        return np.stack(bev_maps, axis=0)  # (B, H_out, W_out)
