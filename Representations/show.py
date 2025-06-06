import numpy as np
import open3d as o3d
import cv2
import os


class LiDARProcessor:
    def __init__(self, lidar_range, image_size, height, width, inclination_angles):
        self.lidar_range = lidar_range
        self.image_size = image_size
        self.height = height
        self.width = width
        self.inclination_angles = inclination_angles

        self.mask = np.zeros(image_size, dtype=np.uint8)
        self.height_map = None
        self.rv_map = None

    def project_points_to_bev_map(self, points):
        L1, W1, H1, L2, W2, H2 = self.lidar_range
        img_row, img_col = self.image_size

        scale_x = img_col / (L2 - L1)
        scale_y = img_row / (W2 - W1)

        height_map = np.full((img_row, img_col), -np.inf)

        u = ((points[:, 0] - L1) * scale_x).astype(int)
        v = ((points[:, 1] - W1) * scale_y).astype(int)
        v = img_row - v

        mask = (u >= 0) & (u < img_col) & (v >= 0) & (v < img_row)
        filtered_points = points[mask]
        u, v = u[mask], v[mask]

        height_feature = filtered_points[:, 2]

        for i in range(len(u)):
            height_map[v[i], u[i]] = max(height_map[v[i], u[i]], height_feature[i])

        height_map[height_map == -np.inf] = -3

        self.mask[v, u] = 1
        self.height_map = height_map

    def project_pcd(self, points):
        x, y, z, intensity = points[:, 0], points[:, 1], points[:, 2], points[:, 3]
        r = np.sqrt(x**2 + y**2 + z**2)
        azimuth = (np.arctan2(y, x) + 2 * np.pi) % (2 * np.pi)
        xy_norm = np.sqrt(x**2 + y**2)
        inclination = np.arctan2(z, xy_norm)

        row_idx = np.argmin(np.abs(inclination[:, None] - self.inclination_angles[None, :]), axis=1)
        col_idx = np.floor((azimuth / (2 * np.pi)) * self.width).astype(int)

        row_idx = np.clip(row_idx, 0, self.height - 1)
        col_idx = np.clip(col_idx, 0, self.width - 1)

        range_view = np.full((self.height, self.width), np.inf, dtype=np.float32)

        np.minimum.at(range_view, (row_idx, col_idx), r)
        range_view[range_view == np.inf] = 0

        self.rv_map = range_view


def load_pcd(file_path):
    pcd = o3d.io.read_point_cloud(file_path)
    xyz = np.asarray(pcd.points)
    intensity = np.zeros((xyz.shape[0], 1))  # dummy intensity if missing
    return np.hstack((xyz, intensity))


def voxel_grid(points, voxel_size):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points[:, :3])
    voxel_down = pcd.voxel_down_sample(voxel_size=voxel_size)
    return voxel_down


def save_colormap_image(image, name, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    norm_img = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    color_img = cv2.applyColorMap(norm_img, cv2.COLORMAP_JET)
    cv2.imwrite(os.path.join(output_dir, f"{name}.png"), color_img)
    #cv2.imshow(name, color_img)

def visualize_open3d(pcd, window_title):
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=window_title)
    vis.add_geometry(pcd)
    vis.run()
    vis.destroy_window()


def main(pcd_file):
    # Params
    lidar_range = (-40, -20, -3, 40, 20, 1)  # [L1, W1, H1, L2, W2, H2]
    image_size = (640, 640)
    height, width = 64, 400
    inclination_angles = np.linspace(2 * np.pi / 180, -24.9 * np.pi / 180, height)

    output_dir = "output_images"

    points = load_pcd(pcd_file)

    processor = LiDARProcessor(lidar_range, image_size, height, width, inclination_angles)
    processor.project_points_to_bev_map(points)
    processor.project_pcd(points)

    # Save BEV height map
    save_colormap_image(processor.height_map, "BEV_Height", output_dir)

    # Save RV map
    save_colormap_image(processor.rv_map, "RV_Range", output_dir)

    # Crop the point cloud to the lidar range
    mask = (
        (points[:, 0] >= lidar_range[0]) & (points[:, 0] <= lidar_range[3]) &
        (points[:, 1] >= lidar_range[1]) & (points[:, 1] <= lidar_range[4]) &
        (points[:, 2] >= lidar_range[2]) & (points[:, 2] <= lidar_range[5])
    )
    points = points[mask]

    # Open3D visualizations
    pcd_o3d = o3d.geometry.PointCloud()
    pcd_o3d.points = o3d.utility.Vector3dVector(points[:, :3])

    voxel_pcd = voxel_grid(points, voxel_size=0.75)

    visualize_open3d(pcd_o3d, "Original Point Cloud")
    visualize_open3d(voxel_pcd, "Voxel Grid Point Cloud")

    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main("000069.pcd")  # Replace with your actual PCD file path