import cv2
import os

class VideoFromFolder:
    def __init__(self, input_folder, fps=10):
        """
        Initialize the video creator from a folder of images.
        
        :param input_folder: Path to the folder containing images
        :param fps: Frames per second for the output video
        """
        # Normalize the input folder path and remove trailing slash
        self.input_folder = input_folder.rstrip('/')
        
        # Get the root folder name to use for video output
        self.root_folder_name = os.path.basename(self.input_folder)
        
        # Ensure outf directory exists
        os.makedirs('outf', exist_ok=True)
        
        # Output video path using root folder name
        self.output_path = f"outf/{self.root_folder_name}_video.mp4"
        
        self.fps = fps
        
        # Validate input folder
        if not os.path.exists(input_folder):
            raise ValueError(f"Image folder {input_folder} does not exist.")
    
    def _get_sorted_image_paths(self):
        """
        Get sorted list of image paths from the folder.
        
        :return: List of sorted image file paths
        """
        # Supported image extensions
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif']
        
        # Get all image files
        image_files = [
            f for f in os.listdir(self.input_folder) 
            if os.path.splitext(f)[1].lower() in image_extensions
        ]
        
        # Sort files (you can customize sorting if needed)
        image_files.sort()
        
        # Create full paths
        image_paths = [
            os.path.join(self.input_folder, img) 
            for img in image_files
        ]
        
        return image_paths
    
    def create_video(self, target_width=None, target_height=None):
        """
        Create a video from images in the folder with robust codec selection.
        
        :param target_width: Optional width to resize images
        :param target_height: Optional height to resize images
        :return: Path to the created video
        """
        # Get sorted image paths
        image_paths = self._get_sorted_image_paths()
        
        if not image_paths:
            raise ValueError("No images found in the specified folder.")
        
        # Read the first image to determine video parameters
        first_image = cv2.imread(image_paths[0])
        
        # Determine image dimensions
        if target_width is None or target_height is None:
            height, width = first_image.shape[:2]
            target_width = width
            target_height = height
        
        # Try multiple codecs
        codecs = [
            cv2.VideoWriter_fourcc(*'mp4v'),  # Most compatible
            cv2.VideoWriter_fourcc(*'avc1'),  # H.264
            cv2.VideoWriter_fourcc(*'XVID'),  # Another common codec
        ]
        
        # Try different codecs until one works
        out = None
        for codec in codecs:
            try:
                out = cv2.VideoWriter(self.output_path, codec, self.fps, (target_width, target_height))
                if out.isOpened():
                    break
            except Exception as e:
                print(f"Codec {codec} failed: {e}")
        
        if out is None or not out.isOpened():
            raise RuntimeError("Could not create VideoWriter with any available codec")
        
        # Write frames
        for image_path in image_paths:
            # Read image
            frame = cv2.imread(image_path)
            
            # Resize if necessary
            if frame.shape[:2] != (target_height, target_width):
                frame = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)
            
            # Write the frame
            out.write(frame)
        
        # Release the video writer
        out.release()
        
        return self.output_path

# Example usage
if __name__ == "__main__":
    try:
        # Specify the folder containing images
        input_folder = '../Architectures/outf/gbev_early_fusion/inference'
        
        # Create video
        video_creator = VideoFromFolder(input_folder)
        output_video = video_creator.create_video(target_width=640, target_height=480)
        print(f"Video created at: {output_video}")
    
    except Exception as e:
        print(f"An error occurred: {e}")