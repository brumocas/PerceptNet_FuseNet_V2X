# -*- coding: utf-8 -*-
# Author: Bruno Costa <up202004966@fe.up.pt>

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
                mask = max_scores > self.threshold
                
                filtered_bboxes, filtered_scores, filtered_classes = [], [], []
                for i in range(bboxes.shape[0]):  # Loop over batch
                    filtered_bboxes.append(bboxes[i][mask[i]])
                    filtered_scores.append(max_scores[i][mask[i]])
                    filtered_classes.append(predicted_classes[i][mask[i]])

                # Go in each img batch and inference
                for img, preds, preds_class, gts in zip(inputs, filtered_bboxes, filtered_classes, gts):
                    print(f"Scene{k}...")
                    labeled_image = self.view_labels(preds, preds_class, gts, img[0].cpu().numpy())
                    # Save the labeled image
                    cv2.imwrite(f"outf/{self.name}/inference/scene_{k}.png", labeled_image)
    
                 
    def view_labels(self, preds, preds_class, gts, base_image=None):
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
        for class_id, xc, yc, w, h in gts:
            # Convert normalized center-format (xc, yc, w, h) back to (x_min, y_min, x_max, y_max)
            x_min = int((xc - w / 2) * width)
            x_max = int((xc + w / 2) * width)
            y_min = int((yc - h / 2) * height)
            y_max = int((yc + h / 2) * height)

            # Define color for the bounding box (Green) 
            color = (0, 255, 0)
            
            # Draw the ground truth bounding box (Green box)
            cv2.rectangle(labeled_image, (x_min, y_min), (x_max, y_max), color, 2)
        

        # Draw Bounding Boxes & Labels 
        for pred, class_id in zip(preds, preds_class):
            # Convert normalized center-format (xc, yc, w, h) back to (x_min, y_min, x_max, y_max)
            xc, yc, w, h = pred
            x_min = int((xc - w / 2) * width)
            x_max = int((xc + w / 2) * width)
            y_min = int((yc - h / 2) * height)
            y_max = int((yc + h / 2) * height)

            # Define color for the bounding box based on class_id
            if class_id == 0:
                color = (0, 0, 255)  # Red for Car
            elif class_id == 1:
                color = (128, 0, 128)  # Purple for Pedestrian
            elif class_id == 2:
                color = (0, 165, 255) # Red for Truck
            
            # Draw the ground truth bounding box (Green box)
            cv2.rectangle(labeled_image, (x_min, y_min), (x_max, y_max), color, 2)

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