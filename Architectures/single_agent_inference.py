import torch
import random
import numpy as np
import os
import argparse  # Added argparse for command-line argument parsing
import cv2

from torch.utils.data import DataLoader
from torchmetrics.detection import MeanAveragePrecision
from tqdm import tqdm  
from models.rtdetr import rtdetr
from data_utils.datasets.rvsingleagentdataset import RvSingleAgentDataset
from data_utils.datasets.tpvsingleagentdataset import TPVSingleAgentDataset
from hypes_yaml.yaml_utils import load_yaml


class ObjectDetectionInference:
    def __init__(self, yaml_file_path, device=None, threshold=0.25, outf='outf/'):
        self.yaml_file_path = yaml_file_path
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.threshold = threshold
        self.parsed_data = None
        self.name = None
        self.model = None
        self.dataset = None
        self.train_dl = None
        self.valid_dl = None
        self.test_dl = None
        self.parse_yaml()
        self.outf = f"{outf}{self.name}/inference"


    def parse_yaml(self):
        """Parse YAML config file and initialize settings."""
        self.parsed_data = load_yaml(self.yaml_file_path)

        # Set random seeds for reproducibility
        SEED = self.parsed_data['model']['args']['seed']
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)

        # Load model architecture name
        self.name = self.parsed_data['name']
        print(f"Inference {self.name} architecture")

        # Initialize dataset class based on configuration
        self.get_dataset()

        # Load datasets
        train = self.dataset(params=self.parsed_data, train=True)
        valid = self.dataset(params=self.parsed_data, train=False)
        self.parsed_data['validate_dir'] = self.parsed_data['test_dir']
        test = self.dataset(params=self.parsed_data, train=False)

        # DataLoader parameters
        BATCH_SIZE = self.parsed_data['model']['args']['batch_size']
        NUM_WORKERS = self.parsed_data['model']['args']['num_workers']
        self.train_dl = DataLoader(train, batch_size=BATCH_SIZE, collate_fn=train.collate_batch, shuffle=True, num_workers=NUM_WORKERS)
        self.valid_dl = DataLoader(valid, batch_size=BATCH_SIZE, collate_fn=train.collate_batch, shuffle=False, num_workers=NUM_WORKERS)
        self.test_dl = DataLoader(test, batch_size=BATCH_SIZE, collate_fn=train.collate_batch, shuffle=False, num_workers=NUM_WORKERS)

        # Load model parameters
        NUM_CLASSES = self.parsed_data['model']['args']['num_classes']
        NUM_CHANNELS = self.parsed_data['model']['args']['num_channels']

        self.model = rtdetr('rtdetr-x.pt', nc=NUM_CLASSES, input_channels=NUM_CHANNELS).to(self.device)

        # Load saved model weights
        SUMMARY_NAME = self.parsed_data['model']['args']['summary_name']
        SAVED_OUTF = self.parsed_data['model']['args']['saved_outf']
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
        
    def inference(self, dataloader, num_inferences):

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
                    cv2.imwrite(f"{self.outf}/scene_{i}.png", labeled_image)
                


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

            # Draw the original bounding box (Green box)
            cv2.rectangle(labeled_image, (x_min, y_min), (x_max, y_max), (0, 0, 255), 1)

        
        # Draw Bounding Boxes & Labels 
        for obj_id, xc, yc, w, h in gts:
            # Convert normalized center-format (xc, yc, w, h) back to (x_min, y_min, x_max, y_max)
            x_min = int((xc - w / 2) * width)
            x_max = int((xc + w / 2) * width)
            y_min = int((yc - h / 2) * height)
            y_max = int((yc + h / 2) * height)

            # Draw the original bounding box (Green box)
            cv2.rectangle(labeled_image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 1)

        return labeled_image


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
    parser.add_argument(
        "--num_inferences", 
        type=int, 
        default=200, 
        help="Number of inference steps to run (default: 10)"
    )
    return parser.parse_args()


if __name__ == '__main__':
    # Parse command-line arguments
    args = parse_args()

    # Initialize evaluator with YAML configuration and threshold
    evaluator = ObjectDetectionInference(yaml_file_path=args.config, threshold=args.threshold, outf='outf/')

    # Run inference
    evaluator.inference(evaluator.test_dl, args.num_inferences)