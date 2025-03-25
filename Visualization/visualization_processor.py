import cv2
import json
import os
import open3d as o3d
import numpy as np

class VisualizationProcessor:
    def __init__(self, image_folder, json_folder, pcd_folder, output_video_image, output_video_pcd):
        self.image_folder = image_folder
        self.json_folder = json_folder
        self.pcd_folder = pcd_folder
        self.output_video_image = output_video_image
        self.output_video_pcd = output_video_pcd

    def visualize_detections_and_create_video(self):
        image_files = sorted([f for f in os.listdir(self.image_folder) if f.endswith('.png')])
        
        video_writer = None
        
        for image_file in image_files:
            image_path = os.path.join(self.image_folder, image_file)
            if "camera1" in image_path:
                image = cv2.imread(image_path)
                if image is None:
                    print(f"Error: Unable to load image {image_path}")
                    continue
                
                if video_writer is None:
                    frame_height, frame_width = image.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    video_writer = cv2.VideoWriter(self.output_video_image, fourcc, 10, (frame_width, frame_height))
                
                if self.json_folder:
                    json_path = os.path.join(self.json_folder, image_file.replace('.png', '.json'))
                    if os.path.exists(json_path):
                        with open(json_path, 'r') as f:
                            data = json.load(f)
                        
                        for detection in data:
                            bbox = detection.get('2d_box', {})
                            xmin, ymin, xmax, ymax = bbox.get('xmin'), bbox.get('ymin'), bbox.get('xmax'), bbox.get('ymax')
                            detection_type = detection.get("type")
                            if None not in (xmin, ymin, xmax, ymax):
                                cv2.rectangle(image, (int(xmin), int(ymin)), (int(xmax), int(ymax)), (0, 0, 255), 1)
                                label = f"{detection_type}" if detection_type else "Unknown"
                                cv2.putText(image, label, (int(xmin), int(ymin) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                
                video_writer.write(image)
        
        if video_writer:
            video_writer.release()
            print(f"Video saved to {self.output_video_image}")

    def visualize_and_save_point_clouds(self):
        pcd_files = sorted([f for f in os.listdir(self.pcd_folder) if f.endswith('.pcd')])
        if not pcd_files:
            print("No .pcd files found in the folder.")
            return
        
        temp_img_folder = os.path.join(self.pcd_folder, "temp_images")
        os.makedirs(temp_img_folder, exist_ok=True)
        video_width, video_height = 0, 0
        
        for idx, pcd_file in enumerate(pcd_files):
            pcd_path = os.path.join(self.pcd_folder, pcd_file)
            pcd = o3d.io.read_point_cloud(pcd_path)
            
            if not pcd.is_empty():
                vis = o3d.visualization.Visualizer()
                vis.create_window(visible=False)
                vis.add_geometry(pcd)
                vis.poll_events()
                vis.update_renderer()
                img_path = os.path.join(temp_img_folder, f"frame_{idx:04d}.png")
                vis.capture_screen_image(img_path)
                vis.destroy_window()
                
                if video_width == 0 and video_height == 0:
                    image = cv2.imread(img_path)
                    video_height, video_width = image.shape[:2]
            else:
                print(f"Failed to load point cloud: {pcd_file}")
        
        images = sorted([os.path.join(temp_img_folder, f) for f in os.listdir(temp_img_folder) if f.endswith('.png')])
        if images:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(self.output_video_pcd, fourcc, 10, (video_width, video_height))
            for img_path in images:
                frame = cv2.imread(img_path)
                video_writer.write(frame)
            video_writer.release()
            print(f"Video saved to {self.output_video_pcd}")
        
        for img_path in images:
            os.remove(img_path)
        os.rmdir(temp_img_folder)

if __name__ == "__main__":
    # DAIR-V2X-C Example
    processor = VisualizationProcessor(
        image_folder="../datasets/DAIR-V2X-C/vehicle-side/image",
        json_folder="../datasets/DAIR-V2X-C/vehicle-side/label/camera",
        pcd_folder="../datasets/DAIR-V2X-C/infrastructure-side/velodyne",
        output_video_image="outf/DAIR-V2X_car_img.mp4",
        output_video_pcd="outf/DAIR-V2X_infra_pcd.mp4"
    )
    #processor.visualize_detections_and_create_video()
    #processor.visualize_and_save_point_clouds()

    # OPV2V Example
    processor = VisualizationProcessor(
        image_folder="/home/bruno/Workspace/Master/MscDissertation/Datasets/OPV2V/test/2021_08_21_09_28_12/623",
        json_folder=None,
        pcd_folder="/home/bruno/Workspace/Master/MscDissertation/Datasets/OPV2V/test/2021_08_21_09_28_12/623",
        output_video_image="outf/OPV2V_car_img_2.mp4",
        output_video_pcd="outf/OPV2V_car_pcd.mp4"
    )
    processor.visualize_detections_and_create_video()
    #processor.visualize_and_save_point_clouds()
    

