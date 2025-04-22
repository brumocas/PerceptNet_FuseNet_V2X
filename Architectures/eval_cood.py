import torch
import random
import numpy as np
import os
import argparse 

from tqdm import tqdm
from ObjectDetection import ObjectDetectionClass
from utils import eval_utils 


class ObjectDetectionEvaluator(ObjectDetectionClass):
    """
    ObjectDetectionEvaluator for multiple datasets and multiple detection models
    """
    def __init__(self, yaml_file_path, weights_path=None):
        super(ObjectDetectionEvaluator, self).__init__(yaml_file_path, weights_path=weights_path)  # Call parent's __init__ method
        # Override evaluation seed for stability
        self.seed = 0 
        self.set_seed()

        # Create the dictionary for evaluation.
        # also store the confidence score for each prediction
        self.result_stat = {0.3: {'tp': [], 'fp': [], 'gt': 0, 'score': []},                
                    0.5: {'tp': [], 'fp': [], 'gt': 0, 'score': []},                
                    0.7: {'tp': [], 'fp': [], 'gt': 0, 'score': []}}
    

    def evaluate_dataloader(self, dataloader):
        """
        Evaluate the object detection model using Mean Average Precision (mAP).
        
        Args:
            dataloader (DataLoader): DataLoader containing images and ground truth annotations.
            
        Returns:
            dict: Evaluation metrics (mAP at different IoU thresholds).
        """

        
        self.model.set_eval()  # Set the model to evaluation mode
        self.model.predict = True
        num_samples = 0
        
        with torch.no_grad():  # Disable gradient computation
            for batch in tqdm(dataloader, desc="Evaluating"):  # Add progress bar
                #print("Loaded data...")
                inputs, labels = list(batch['ego'].values())[:2]
                

                # Move inputs and ground truths to the device
                inputs = inputs.to(self.device).float()
                gts = labels.to(self.device)
                
                # Forward pass
                bboxes, scores = self.model(inputs)

                # Ensure scores are tensor of type float
                scores = scores.float()
                
                # Filter predictions based on threshold
                mask = scores > self.threshold
                mask = mask.squeeze(-1)  # Ensure mask is 2D: [batch, num_boxes]
                
                filtered_bboxes, filtered_scores = [], []
                for i in range(bboxes.shape[0]):  # Loop over batch
                    filtered_bboxes.append(bboxes[i][mask[i]])
                    filtered_scores.append(scores[i][mask[i]])
                
                # Prepare predictions for evaluation
                preds = [
                    {
                        "boxes": b,
                        "scores": s.squeeze(-1),
                        "labels": torch.zeros(s.shape[0], dtype=torch.int64, device=s.device)  # All predictions are class 0
                    } for b, s in zip(filtered_bboxes, filtered_scores)
                ]
                
                # Prepare ground truths for evaluation with non-zero filtering (Remove zeros that are padded in the collate function to create batches)
                gts_processed = []
                for g in gts:
                    # Check tensor dimensions and handle appropriately
                    if g.dim() == 1:
                        # For 1D tensor, use simple indexing
                        if len(g) >= 5:  # Make sure g has enough elements
                            non_zero_mask = torch.sum(g[1:5].abs()) > 0
                        else:
                            non_zero_mask = torch.sum(g.abs()) > 0
                    else:
                        # For 2D tensor, use the original indexing
                        non_zero_mask = torch.sum(g[:, 1:5].abs(), dim=1) > 0
                    
                    # Only keep non-zero boxes
                    valid_boxes = g[non_zero_mask]
                    
                    # Create ground truth dict with valid boxes
                    if len(valid_boxes) > 0:
                        gts_processed.append({
                            "boxes": valid_boxes[:, 1:5],  # Extract bounding boxes (assuming column 0 is label)
                            "labels": valid_boxes[:, 0].to(torch.int64)  # Extract labels from column 0
                        })
                    else:
                        # If no valid boxes, add an empty dict with tensors on the correct device
                        gts_processed.append({
                            "boxes": torch.zeros((0, 4), device=self.device),
                            "labels": torch.zeros(0, dtype=torch.int64, device=self.device)
                        })

                # NOTE: Only works with batchsize of ONE
                # Passing the first batch
                eval_utils.calculate_tp_fp(preds[0]["boxes"],
                                        preds[0]["scores"],
                                        gts_processed[0]['boxes'],
                                        self.result_stat,
                                        0.3)
                eval_utils.calculate_tp_fp(preds[0]["boxes"],
                                        preds[0]["scores"],
                                        gts_processed[0]['boxes'],
                                        self.result_stat,
                                        0.5)
                eval_utils.calculate_tp_fp(preds[0]["boxes"],
                                        preds[0]["scores"],
                                        gts_processed[0]['boxes'],
                                        self.result_stat,
                                        0.7)

                # Make sure preds and gts_processed have the same length
                assert len(preds) == len(gts_processed), f"Mismatch between predictions ({len(preds)}) and ground truths ({len(gts_processed)})"
                
                # Update metrics
                num_samples += len(inputs)
        
        # Compute evaluation metrics
        eval_utils.eval_final_results(self.result_stat,
                                True)


    def evaluate_all(self):
        """Evaluate train, validation, and test datasets."""

        #print("Evaluating Train Data:")
        #self.evaluate_dataloader(self.train_dl)

        #print("Evaluating Validation Data:")
        #self.evaluate_dataloader(self.valid_dl)

        print("Evaluating Test Data:")
        self.evaluate_dataloader(self.test_dl)


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Object Detection Model Evaluator")
    parser.add_argument(
        "--config", 
        required=True, 
        help="Path to the YAML configuration file (e.g., '/Architectures/hypes_yaml/tpv_single_agent.yaml')"
    )
    parser.add_argument(
        "--weights", 
        required=True, 
        help="Path to the model weights file (e.g., 'Architectures/runs_server/tpv_train_cart_best.pth')"
    )
    return parser.parse_args()


if __name__ == '__main__':
    # Parse command-line arguments
    args = parse_args()

    # Initialize evaluator with YAML configuration and threshold
    evaluator = ObjectDetectionEvaluator(yaml_file_path=args.config, weights_path=args.weights)

    # Evaluate the model on train, validation, and test datasets
    evaluator.evaluate_all()