import torch
import random
import numpy as np
import os
import argparse  # Added argparse for command-line argument parsing

from torch.utils.data import DataLoader
from torchmetrics.detection import MeanAveragePrecision
from tqdm import tqdm  
from models.rtdetr_model import rtdetr
from data_utils.datasets.rvsingleagentdataset import RvSingleAgentDataset
from data_utils.datasets.tpvsingleagentdataset import TPVSingleAgentDataset
from data_utils.datasets.bevsingleagentdataset import BEVSingleAgentDataset
from data_utils.datasets.tpvearlyfusiondataset import TPVEarlyFusionDataset
from data_utils.datasets.fpvsingleagentdataset import FPVSingleAgentDataset
from data_utils.datasets.twopvsingleagentdataset import TwoPVSingleAgentDataset
from data_utils.datasets.gbevsingleagentdataset import GBEVSingleAgentDataset
from data_utils.datasets.gbevearlyfusiondataset import GBEVEarlyFusionDataset
from data_utils.datasets.fbevsingleagentdataset import FBEVSingleAgentDataset
from data_utils.datasets.fbevearlyfusiondataset import FBEVEarlyFusionDataset
from hypes_yaml.yaml_utils import load_yaml


class ObjectDetectionEvaluator:
    """
    ObjectDetectionEvaluator for multiple datasets and multiple detection models
    """
    def __init__(self, yaml_file_path, weight_file_path=None):
        self.yaml_file_path = yaml_file_path # Load config file
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # GPU or CPU

        # Parse yaml data
        self.parsed_data = load_yaml(self.yaml_file_path) 

        # Sets random seed for reproducibility
        self.seed = 0 # Fixed for Eval and Inference
        self.set_seed() 

        # Dataset
        print(f"Dataset:", self.parsed_data['root_dir'])
        
        # Architecture name
        self.name = self.parsed_data['name']
        print(f"Evaluating {self.name} architecture")

        # Modality
        print(f"Modality:", self.parsed_data['modality'])

        # Get corresponding dataset class
        self.get_dataset()

        # Load datasets
        self.train = self.dataset(params=self.parsed_data, train=True)
        self.valid = self.dataset(params=self.parsed_data, train=False)
        self.parsed_data['validate_dir'] = self.parsed_data['test_dir']
        self.test = self.dataset(params=self.parsed_data, train=False)

        # DataLoader parameters
        self.batch_size = self.parsed_data['model']['args']['batch_size']
        self.num_workers = self.parsed_data['model']['args']['num_workers']
        self.train_dl = DataLoader(self.train, batch_size=self.batch_size, collate_fn=self.train.collate_batch, shuffle=True, num_workers=self.num_workers)
        self.valid_dl = DataLoader(self.valid, batch_size=self.batch_size, collate_fn=self.valid.collate_batch, shuffle=False, num_workers=self.num_workers)
        self.test_dl = DataLoader(self.test, batch_size=self.batch_size, collate_fn=self.test.collate_batch, shuffle=False, num_workers=self.num_workers)

        # Create model
        self.num_classes = self.parsed_data['model']['args']['num_classes']
        self.num_channels = self.parsed_data['model']['args']['num_channels']
        self.threshold  = self.parsed_data['model']['args']['threshold']
        self.lr = self.parsed_data['model']['args']['lr']
        self.num_epochs = self.parsed_data['model']['args']['epochs']
        self.summary_name = self.parsed_data['model']['args']['summary_name']
        self.model = rtdetr('rtdetr-x.pt', nc=self.num_classes, input_channels=self.num_channels).to(self.device)

        # Ensure the model is loaded correctly
        if not os.path.exists(weight_file_path):
            raise FileNotFoundError(f"Model weights file not found: {weight_file_path}")
        self.model.load(weight_file_path)


    def set_seed(self):
        """Set random seed for reproducibility"""
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
    

    def get_dataset(self):
        """Set dataset class based on architecture name."""
        if self.name == "rv_single_agent":
            self.dataset = RvSingleAgentDataset
        elif self.name == "tpv_single_agent":
            self.dataset = TPVSingleAgentDataset
        elif self.name == "bev_single_agent":
            self.dataset = BEVSingleAgentDataset
        elif self.name == "tpv_early_fusion":
            self.dataset = TPVEarlyFusionDataset
        elif self.name == "fpv_single_agent":
            self.dataset = FPVSingleAgentDataset
        elif self.name == "2pv_single_agent":
            self.dataset = TwoPVSingleAgentDataset
        elif self.name == "gbev_single_agent":
            self.dataset = GBEVSingleAgentDataset
        elif self.name == "gbev_early_fusion":
            self.dataset = GBEVEarlyFusionDataset
        elif self.name == "fbev_single_agent":
            self.dataset = FBEVSingleAgentDataset
        elif self.name == "fbev_early_fusion":
            self.dataset = FBEVEarlyFusionDataset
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
                #print("Loaded data...")
                inputs, labels = list(batch['ego'].values())[:2]
                

                # Move inputs and ground truths to the device
                inputs = inputs.to(self.device).float()
                gts = labels.to(self.device)
                
                #print("Predicting...")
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
                
                # Update metrics
                metric.update(preds, gts_processed)
                num_samples += len(inputs)
        
        # Compute evaluation metrics
        results = metric.compute()
        
        return {
            "num_samples": num_samples,
            "mAP": results['map'],
            "mAP_0.5": results['map_50'],
            "mAP_0.75": results['map_75']
        }


    def evaluate_all(self):
        """Evaluate train, validation, and test datasets."""
        train_results = None
        valid_results = None
        test_results = None

        #print("Evaluating Train Data:")
        #train_results = self.evaluate_dataloader(self.train_dl)
        #print(f"Train Results: {train_results}")

        #print("Evaluating Validation Data:")
        #valid_results = self.evaluate_dataloader(self.valid_dl)
        #print(f"Validation Results: {valid_results}")

        print("Evaluating Test Data:")
        test_results = self.evaluate_dataloader(self.test_dl)
        print(f"Test Results: {test_results}")


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Object Detection Model Evaluator")
    parser.add_argument(
        "--config", 
        required=True, 
        help="Path to the YAML configuration file (e.g., '/Architectures/hypes_yaml/tpv_single_agent.yaml')"
    )
    parser.add_argument(
        "--weight", 
        required=True, 
        help="Path to the model weight file (e.g., 'Architectures/runs_server/tpv_train_cart_best.pth')"
    )
    return parser.parse_args()


if __name__ == '__main__':
    # Parse command-line arguments
    args = parse_args()

    # Initialize evaluator with YAML configuration and threshold
    evaluator = ObjectDetectionEvaluator(yaml_file_path=args.config, weight_file_path=args.weight)

    # Evaluate the model on train, validation, and test datasets
    evaluator.evaluate_all()