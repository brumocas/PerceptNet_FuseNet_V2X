import cv2
import os
import glob
import re
from tqdm import tqdm
import numpy as np
from PIL import Image

# Global Variables
IMAGES_FOLDER = "/home/bruno/Workspace/Master/MscDissertation/Architectures_OPV2V/outf/rv_early_fusion/paper/opv2v/culver/collab_yolo11"  # Folder containing the saved frames
OUTPUT_VIDEO_PATH = "outf/rv_collab_yolo11.mp4"  # Output video path
OUTPUT_FPS = 15  # Desired output video FPS
VIDEO_CODEC = 'mp4v'  # Video codec ('mp4v', 'XVID', 'MJPG', etc.)
OUTPUT_RESOLUTION = (640, 128)  # None to use original image size, or (width, height) tuple

def extract_frame_number(filename):
    """
    Extract frame number from filename for proper sorting
    Expected format: videoname_frame_XXXXXX_t_XX.XXs_det_X.png
    """
    match = re.search(r'scene_(\d+)', filename)
    if match:
        return int(match.group(1))
    return 0

def get_sorted_image_paths(folder_path):
    """
    Get all image paths from folder and sort them by frame number
    """
    # Get all image files
    image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tiff']
    image_paths = []
    
    for extension in image_extensions:
        pattern = os.path.join(folder_path, extension)
        image_paths.extend(glob.glob(pattern))
    
    if not image_paths:
        raise ValueError(f"No images found in folder: {folder_path}")
    
    # Sort by frame number
    image_paths.sort(key=lambda x: extract_frame_number(os.path.basename(x)))
    
    return image_paths

def create_video_from_images(image_paths, output_path, fps, codec, target_resolution=None):
    """
    Create video from list of image paths
    """
    if not image_paths:
        raise ValueError("No image paths provided")
    
    # Read first image to get dimensions
    first_image = cv2.imread(image_paths[0])
    if first_image is None:
        raise ValueError(f"Could not read first image: {image_paths[0]}")
    
    # Set output resolution
    if target_resolution is None:
        height, width = first_image.shape[:2]
        target_resolution = (width, height)
    else:
        width, height = target_resolution
    
    print(f"Output resolution: {width}x{height}")
    print(f"Output FPS: {fps}")
    print(f"Codec: {codec}")
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*codec)
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        raise ValueError(f"Could not open video writer with codec {codec}")
    
    # Process each image
    for i, image_path in enumerate(tqdm(image_paths, desc="Creating video")):
        try:
            # Read image
            img = cv2.imread(image_path)
            if img is None:
                tqdm.write(f"WARNING: Could not read image {image_path}, skipping...")
                continue
            
            # Resize if necessary
            if img.shape[:2] != (height, width):
                img = cv2.resize(img, (width, height))
            
            # Write frame to video
            out.write(img)
            
        except Exception as e:
            tqdm.write(f"ERROR processing {image_path}: {e}")
            continue
    
    # Release video writer
    out.release()
    print(f"Video saved to: {output_path}")

def get_video_info(image_paths):
    """
    Extract information about the video from image filenames
    """
    if not image_paths:
        return None
    
    # Get video name from first image
    first_filename = os.path.basename(image_paths[0])
    video_name_match = re.match(r'(.+?)_frame_', first_filename)
    video_name = video_name_match.group(1) if video_name_match else "unknown"
    
    # Count total frames and frames with detections
    total_frames = len(image_paths)
    frames_with_detections = 0
    
    for path in image_paths:
        filename = os.path.basename(path)
        det_match = re.search(r'det_(\d+)', filename)
        if det_match and int(det_match.group(1)) > 0:
            frames_with_detections += 1
    
    # Extract time range
    first_time_match = re.search(r't_(\d+\.\d+)s', os.path.basename(image_paths[0]))
    last_time_match = re.search(r't_(\d+\.\d+)s', os.path.basename(image_paths[-1]))
    
    start_time = float(first_time_match.group(1)) if first_time_match else 0
    end_time = float(last_time_match.group(1)) if last_time_match else 0
    
    return {
        'video_name': video_name,
        'total_frames': total_frames,
        'frames_with_detections': frames_with_detections,
        'start_time': start_time,
        'end_time': end_time,
        'duration': end_time - start_time
    }

def main():
    print(f"\n{'='*60}")
    print(f"Images to Video Converter")
    print(f"Input folder: {IMAGES_FOLDER}")
    print(f"Output video: {OUTPUT_VIDEO_PATH}")
    print(f"{'='*60}")
    
    # Check if input folder exists
    if not os.path.exists(IMAGES_FOLDER):
        print(f"ERROR: Input folder not found: {IMAGES_FOLDER}")
        return
    
    try:
        # Get sorted image paths
        print("Scanning for images...")
        image_paths = get_sorted_image_paths(IMAGES_FOLDER)
        print(f"Found {len(image_paths)} images")
        
        # Get video information
        video_info = get_video_info(image_paths)
        if video_info:
            print(f"\nVideo Information:")
            print(f"  Original video: {video_info['video_name']}")
            print(f"  Time range: {video_info['start_time']:.2f}s to {video_info['end_time']:.2f}s")
            print(f"  Duration: {video_info['duration']:.2f}s")
            print(f"  Total frames: {video_info['total_frames']}")
            print(f"  Frames with detections: {video_info['frames_with_detections']}")
            print(f"  Detection rate: {(video_info['frames_with_detections']/video_info['total_frames'])*100:.1f}%")
        
        # Create output directory if it doesn't exist
        output_dir = os.path.dirname(OUTPUT_VIDEO_PATH)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # Create video
        print(f"\nCreating video...")
        create_video_from_images(
            image_paths, 
            OUTPUT_VIDEO_PATH, 
            OUTPUT_FPS, 
            VIDEO_CODEC, 
            OUTPUT_RESOLUTION
        )
        
        # Calculate output video duration
        output_duration = len(image_paths) / OUTPUT_FPS
        
        print(f"\n{'='*60}")
        print(f"VIDEO CREATION COMPLETE!")
        print(f"Input: {len(image_paths)} images")
        print(f"Output: {OUTPUT_VIDEO_PATH}")
        print(f"Output FPS: {OUTPUT_FPS}")
        print(f"Output duration: {output_duration:.2f}s")
        print(f"{'='*60}")
        
    except Exception as e:
        print(f"ERROR: {e}")

if __name__ == "__main__":
    main()