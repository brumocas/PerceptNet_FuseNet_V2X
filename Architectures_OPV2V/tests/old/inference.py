import torch
import random
import numpy as np
import os
import argparse  # Added argparse for command-line argument parsing
import cv2

from torch.utils.data import DataLoader 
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


class ObjectDetectionInference:
    """
    ObjectDetectionInference for multiple datasets and multiple detection models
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
        print(f"Inferencing {self.name} architecture")

        # Modality
        print(f"Modality:", self.parsed_data['modality'])
        
        # Ensure outf exists to save inference data
        os.makedirs(f"outf/{self.name}/inference/", exist_ok=True)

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
        

    def inference(self, dataloader, num_inferences):
        """
        Inference on the given dataloader
        """
        self.model.set_eval()
        self.model.predict = True
        
        i = 0
        with torch.no_grad():  # Disable gradient computation
            for batch in dataloader:  # Add progress bar
                i += 1
                if i > num_inferences:
                    break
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
                for j in range(bboxes.shape[0]):  # Loop over batch
                    filtered_bboxes.append(bboxes[j][mask[j]])
                    filtered_scores.append(scores[j][mask[j]])

                # Go in each img batch and inference
                for img, preds, gts in zip(inputs, filtered_bboxes, gts):
                    print(f"Scene{i}...")
                    labeled_image = self.view_labels(preds, gts, img[0].cpu().numpy())
                    # Save the labeled image
                    cv2.imwrite(f"outf/{self.name}/inference/scene_{i}.png", labeled_image)
    
                 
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

        """       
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

        z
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
        "--weight", 
        required=True, 
        help="Path to the model weight file (e.g., 'Architectures/runs_server/tpv_train_cart_best.pth')"
    )
    parser.add_argument(
        "--num_inferences", 
        type=int, 
        default=50, 
        help="Number of inference steps to run"
    )
    return parser.parse_args()


if __name__ == '__main__':
    # Parse command-line arguments
    args = parse_args()

    # Initialize inference with YAML configuration and threshold
    evaluator = ObjectDetectionInference(yaml_file_path=args.config, weight_file_path=args.weight)

    # Run inference in the test dataset
    evaluator.inference(evaluator.test_dl, args.num_inferences)