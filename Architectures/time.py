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


    def inference_time(self, dataloader, num_inferences, warmup_steps=5):
        """
        Measure the average inference time (forward pass only) over a specified number of batches.
        
        Args:
            dataloader (DataLoader): The DataLoader to iterate over.
            num_inferences (int): Number of timed inference steps.
            warmup_steps (int): Number of warm-up steps using random noise.
        """
        self.model.set_eval()  # Set model to evaluation mode
        self.model.predict = True  # Custom flag if needed

        # --------------------------
        # 🔥 GPU Warm-Up with Noise
        # --------------------------
        print(f"Running {warmup_steps} warm-up steps with random noise...")
        with torch.no_grad():
            for _ in range(warmup_steps):
                # Assume input shape from a sample batch
                sample_batch = next(iter(dataloader))
                input_sample = list(sample_batch['ego'].values())[0]
                noise = torch.randn_like(input_sample).to(self.device).float()
                _ = self.model(noise)

            # --------------------------
            # ⏱️ Timed Inference
            # --------------------------
            print(f"Running {num_inferences} timed inferences...")
            timings = []
            dataloader_iter = iter(dataloader)

            for _ in tqdm(range(num_inferences), desc="Running Inference"):
                try:
                    batch = next(dataloader_iter)
                except StopIteration:
                    break

                inputs, _ = list(batch['ego'].values())[:2]
                inputs = inputs.to(self.device).float()

                torch.cuda.synchronize()
                start = time.perf_counter()

                _ = self.model(inputs)

                torch.cuda.synchronize()
                end = time.perf_counter()

                timings.append((end - start) * 1000)  # ms

            avg_time = sum(timings) / len(timings)
            print(f"Average inference time: {avg_time:.4f} ms over {len(timings)} batches")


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
    evaluator = ObjectDetectionTime(yaml_file_path=args.config, weights_path=args.weights)

    # Run inference in the test dataset
    evaluator.inference_time(evaluator.test_dl, args.num_inferences)