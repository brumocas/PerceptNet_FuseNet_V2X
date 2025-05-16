import torch
import random
import numpy as np
import os
import argparse  # Added argparse for command-line argument parsing
import cv2

from ObjectDetection import ObjectDetectionClass


class ObjectDetectionInference(ObjectDetectionClass):
    """
    ObjectDetectionInference for multiple datasets and multiple detection models
    """
    def __init__(self, yaml_file_path, weights_path=None):
        super(ObjectDetectionInference, self).__init__(yaml_file_path, weights_path=weights_path)  # Call parent's __init__ method

        # Set fixed seed for eval (Override)
        self.seed = 0
        self.set_seed()

        # Ensure outf exists to save inference data
        os.makedirs(f"outf/{self.name}/inference/", exist_ok=True)


    def inference(self, dataloader, num_inferences):
        """
        Inference on the given dataloader
        """
        self.model.set_eval()
        self.model.predict = True
        
        k = 0
        with torch.no_grad():  # Disable gradient computation
            for batch in dataloader:  # Add progress bar
                k += 1
                if k > num_inferences:
                    break
                inputs, labels = list(batch['ego'].values())[:2]

                # Move inputs and ground truths to the device
                inputs = inputs.to(self.device).float()
                gts = labels.to(self.device)

                # Forward pass
                bboxes, scores = self.model(inputs)

                # Ensure scores are tensor of type float
                scores = scores.float()
                
                # Get the highest score and corresponding class for each box
                max_scores, predicted_classes = torch.max(scores, dim=-1)
                
                # Filter predictions based on threshold
                mask = max_scores > 0.25
                
                filtered_bboxes, filtered_scores, filtered_classes = [], [], []
                for i in range(bboxes.shape[0]):  # Loop over batch
                    filtered_bboxes.append(bboxes[i][mask[i]])
                    filtered_scores.append(max_scores[i][mask[i]])
                    filtered_classes.append(predicted_classes[i][mask[i]])

                # Go in each img batch and inference
                for img, preds, gts in zip(inputs, filtered_bboxes, gts):
                    print(f"Scene{k}...")
                    labeled_image = self.view_labels(preds, gts, img[0].cpu().numpy())
                    # Save the labeled image
                    cv2.imwrite(f"outf/{self.name}/inference/scene_{k}.png", labeled_image)
    
                 
    def view_labels(self, preds, gts, base_image=None):
        """
        Visualize preds and gts 2D bounding boxes in the BEV image.
        """
        width = self.parsed_data['postprocess']['args']['width']
        height = self.parsed_data['postprocess']['args']['height']
        
        # Initialize Background Image
        if base_image is None:
            labeled_image = np.zeros((height, width, 3), dtype=np.uint8)  # Black background
        else:
            # Normalize range values to [0, resolution] for grayscale or colormap mapping
            base_image = cv2.normalize(base_image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            # Ensure base_image is uint8
            base_image = base_image.astype(np.uint8)

            # Convert grayscale to RGB if needed
            if len(base_image.shape) == 2:
                base_image = cv2.cvtColor(base_image, cv2.COLOR_GRAY2BGR)

            labeled_image = base_image.copy()
        
        
        # Draw Bounding Boxes & Labels 
        for xc, yc, w, h in preds:
            # Convert normalized center-format (xc, yc, w, h) back to (x_min, y_min, x_max, y_max)
            x_min = int((xc - w / 2) * width)
            x_max = int((xc + w / 2) * width)
            y_min = int((yc - h / 2) * height)
            y_max = int((yc + h / 2) * height)
            
            # Draw the ground truth bounding box (Green box)
            cv2.rectangle(labeled_image, (x_min, y_min), (x_max, y_max), (0, 0, 255), 2)
        
        
        # Draw Bounding Boxes & Labels 
        for obj_id, xc, yc, w, h in gts:
            # Convert normalized center-format (xc, yc, w, h) back to (x_min, y_min, x_max, y_max)
            x_min = int((xc - w / 2) * width)
            x_max = int((xc + w / 2) * width)
            y_min = int((yc - h / 2) * height)
            y_max = int((yc + h / 2) * height)
            
            # Draw the ground truth bounding box (Green box)
            cv2.rectangle(labeled_image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 1)

        """
        # Draw Bounding Boxes & Labels
        for xc, yc, w, h in preds:
            # Convert normalized center-format (xc, yc, w, h) back to (x_min, y_min, x_max, y_max)
            x_min = int((xc - w / 2) * width)
            x_max = int((xc + w / 2) * width)
            y_min = int((yc - h / 2) * height)
            y_max = int((yc + h / 2) * height)
            
            # Draw the prediction bounding box (Red box with dashed line)
            # Create dashed line effect
            dash_length = 2
            for i in range(x_min, x_max, dash_length*2):
                x_end = min(i + dash_length, x_max)
                cv2.line(labeled_image, (i, y_min), (x_end, y_min), (0, 0, 255), 1)
                cv2.line(labeled_image, (i, y_max), (x_end, y_max), (0, 0, 255), 1)
            
            for i in range(y_min, y_max, dash_length*2):
                y_end = min(i + dash_length, y_max)
                cv2.line(labeled_image, (x_min, i), (x_min, y_end), (0, 0, 255), 1)
                cv2.line(labeled_image, (x_max, i), (x_max, y_end), (0, 0, 255), 1)
        """      
        return labeled_image


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Object Detection Model Inference")
    parser.add_argument(
        "--config", 
        required=True, 
        help="Path to the YAML configuration file (e.g., '../Architectures/hypes_yaml/tpv_single_agent.yaml')"
    )
    parser.add_argument(
        "--weights", 
        required=True, 
        help="Path to the model weights file (e.g., 'Architectures/runs_server/tpv_train_cart_best.pth')"
    )
    parser.add_argument(
        "--num_inferences", 
        type=int, 
        default=500, 
        help="Number of inference steps to run"
    )
    return parser.parse_args()


if __name__ == '__main__':
    # Parse command-line arguments
    args = parse_args()

    # Initialize inference with YAML configuration and threshold
    evaluator = ObjectDetectionInference(yaml_file_path=args.config, weights_path=args.weights)

    # Run inference in the test dataset
    evaluator.inference(evaluator.test_dl, args.num_inferences)