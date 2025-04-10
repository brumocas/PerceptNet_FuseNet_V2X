import torch
import random
import numpy as np
import os
import argparse  # Added argparse for command-line argument parsing
import cv2
import time

from tqdm import tqdm
from ObjectDetection import ObjectDetectionClass


class ObjectDetectionTime(ObjectDetectionClass):
    """
    ObjectDetectionTime for multiple datasets and multiple detection models
    """
    def __init__(self, yaml_file_path, weights_path=None):
        super(ObjectDetectionTime, self).__init__(yaml_file_path, weights_path=weights_path)  # Call parent's __init__ method

        # Set fixed seed for eval (Override)
        self.seed = 0
        self.set_seed()

    def inference_time(self, dataloader, num_inferences):
        """
        Get Inference time on the given dataloader
        """
        self.model.set_eval()
        self.model.predict = True
        
        i = 0
        with torch.no_grad():  # Disable gradient computation
            # Start Timer
            start = time.perf_counter()
            
            for batch in tqdm(dataloader, total=num_inferences, desc="Running Inference"):
                i += 1
                if i > num_inferences:
                    break
                inputs, labels = list(batch['ego'].values())[:2]

                # Move inputs and ground truths to the device
                inputs = inputs.to(self.device).float()
                gts = labels.to(self.device)

                # Forward pass
                bboxes, scores = self.model(inputs)

            # Stop Timer
            end = time.perf_counter()
            total_time = (end - start) * 1000/(num_inferences)  # convert to milliseconds
            print(f"Execution time: {total_time:.4f} ms")

        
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
        default=1000, 
        help="Number of inference steps to run"
    )
    return parser.parse_args()


if __name__ == '__main__':
    # Parse command-line arguments
    args = parse_args()

    # Initialize inference with YAML configuration and threshold
    evaluator = ObjectDetectionTime(yaml_file_path=args.config, weights_path=args.weights)

    # Run inference in the test dataset
    evaluator.inference_time(evaluator.test_dl, args.num_inferences)