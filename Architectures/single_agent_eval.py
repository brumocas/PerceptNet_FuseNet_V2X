import torch
import random
import numpy as np
import os
import argparse  # Added argparse for command-line argument parsing

from torch.utils.data import DataLoader
from torchmetrics.detection import MeanAveragePrecision
from tqdm import tqdm  
from models.rtdetr import rtdetr
from data_utils.datasets.rvsingleagentdataset import RvSingleAgentDataset
from data_utils.datasets.tpvsingleagentdataset import TPVSingleAgentDataset
from hypes_yaml.yaml_utils import load_yaml


class ObjectDetectionEvaluator:
    def __init__(self, yaml_file_path, device=None, threshold=0.25):
        self.yaml_file_path = yaml_file_path
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.threshold = threshold
        self.name = None
        self.model = None
        self.dataset = None
        self.train_dl = None
        self.valid_dl = None
        self.test_dl = None
        self.parse_yaml()


    def parse_yaml(self):
        """Parse YAML config file and initialize settings."""
        parsed_data = load_yaml(self.yaml_file_path)

        # Set random seeds for reproducibility
        SEED = parsed_data['model']['args']['seed']
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)

        # Load model architecture name
        self.name = parsed_data['name']
        print(f"Evaluating {self.name} architecture")

        # Initialize dataset class based on configuration
        self.get_dataset()

        # Load datasets
        train = self.dataset(params=parsed_data, train=True)
        valid = self.dataset(params=parsed_data, train=False)
        parsed_data['validate_dir'] = parsed_data['test_dir']
        test = self.dataset(params=parsed_data, train=False)

        # DataLoader parameters
        BATCH_SIZE = 1
        NUM_WORKERS = parsed_data['model']['args']['num_workers']
        self.train_dl = DataLoader(train, batch_size=BATCH_SIZE, collate_fn=train.collate_batch, shuffle=True, num_workers=NUM_WORKERS)
        self.valid_dl = DataLoader(valid, batch_size=BATCH_SIZE, collate_fn=train.collate_batch, shuffle=False, num_workers=NUM_WORKERS)
        self.test_dl = DataLoader(test, batch_size=BATCH_SIZE, collate_fn=train.collate_batch, shuffle=False, num_workers=NUM_WORKERS)

        # Load model parameters
        NUM_CLASSES = parsed_data['model']['args']['num_classes']
        NUM_CHANNELS = parsed_data['model']['args']['num_channels']

        self.model = rtdetr('rtdetr-x.pt', nc=NUM_CLASSES, input_channels=NUM_CHANNELS).to(self.device)

        # Load saved model weights
        SUMMARY_NAME = parsed_data['model']['args']['summary_name']
        SAVED_OUTF = parsed_data['model']['args']['saved_outf']
        saved_path = f'{SAVED_OUTF}/{SUMMARY_NAME}.pth'

        # Ensure the model is loaded correctly
        if not os.path.exists(saved_path):
            raise FileNotFoundError(f"Model weights file not found: {saved_path}")
        self.model.load(saved_path)


    def get_dataset(self):
        """Set dataset class based on architecture name."""
        if self.name == "rv_single_agent":
            self.dataset = RvSingleAgentDataset
        elif self.name == "tpv_single_agent":
            self.dataset = TPVSingleAgentDataset
        else:
            raise ValueError(f"Unsupported dataset name: {self.name}")


    def evaluate_dataloader(self, dataloader):
        """
        Evaluate the object detection model using Mean Average Precision (mAP).

        Args:
            dataloader (DataLoader): DataLoader containing images and ground truth annotations.

        Returns:
            dict: Evaluation metrics (mAP at different IoU thresholds).
        """
        metric = MeanAveragePrecision(box_format="cxcywh", iou_thresholds=[0.5, 0.7, 0.75])

        self.model.set_eval()  # Set the model to evaluation mode
        self.model.predict = True
        num_samples = 0

        with torch.no_grad():  # Disable gradient computation
            for batch in tqdm(dataloader, desc="Evaluating"):  # Add progress bar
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

                # Prepare ground truths for evaluation
                gts = [
                    {
                        "boxes": g[:, 1:5],  # Extract bounding boxes
                        "labels": g[:, 4].to(torch.int64)  # Class labels
                    } for g in gts
                ]

                # Update metrics
                metric.update(preds, gts)
                num_samples += len(inputs)

        # Compute evaluation metrics
        results = metric.compute()

        return {
            "num_samples": num_samples,
            "mAP_0.5": results['map_50'],
            "mAP_0.7": results['map'],
            "mAP_0.75": results['map_75']
        }

    def evaluate_all(self):
        """Evaluate train, validation, and test datasets."""
        print("Evaluating Train Data:")
        train_results = self.evaluate_dataloader(self.train_dl)
        print("Evaluating Validation Data:")
        valid_results = self.evaluate_dataloader(self.valid_dl)
        print("Evaluating Test Data:")
        test_results = self.evaluate_dataloader(self.test_dl)

        return train_results, valid_results, test_results


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Object Detection Model Evaluator")
    parser.add_argument(
        "--config", 
        required=True, 
        help="Path to the YAML configuration file (e.g., '../Architectures/hypes_yaml/tpv_single_agent.yaml')"
    )
    parser.add_argument(
        "--threshold", 
        type=float, 
        default=0.25, 
        help="Threshold for object detection predictions (default: 0.25)"
    )
    return parser.parse_args()


if __name__ == '__main__':
    # Parse command-line arguments
    args = parse_args()

    # Initialize evaluator with YAML configuration and threshold
    evaluator = ObjectDetectionEvaluator(yaml_file_path=args.config, threshold=args.threshold)

    # Evaluate the model on train, validation, and test datasets
    train_results, valid_results, test_results = evaluator.evaluate_all()

    # Optionally, print or save the results
    print(f"Train Results: {train_results}")
    print(f"Validation Results: {valid_results}")
    print(f"Test Results: {test_results}")