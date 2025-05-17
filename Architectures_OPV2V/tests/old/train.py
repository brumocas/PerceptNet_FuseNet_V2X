import torch
import random
import numpy as np
import os
import argparse  # Added argparse for command-line argument parsing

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


class ObjectDetectionTrainer:
    """
    ObjectDetectionTrainer for multiple datasets and multiple detection models
    """
    def __init__(self, yaml_file_path, pre_weights_path=None):
        self.yaml_file_path = yaml_file_path  # Load config file
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # GPU or CPU

        # Parse yaml data
        self.parsed_data = load_yaml(self.yaml_file_path) 

        # Output folder
        self.saved_outf = self.parsed_data['model']['args']['saved_outf']  

        # Sets random seed for reproducibility
        self.seed = self.parsed_data['model']['args']['seed'] 
        self.set_seed() 

        # Dataset
        print(f"Dataset:", self.parsed_data['root_dir'])
        
        # Architecture name
        self.name = self.parsed_data['name']
        print(f"Architecture: {self.name} ")

        # Modality
        print(f"Modality:", self.parsed_data['modality'])

        # Summary Name
        self.summary_name = self.parsed_data['model']['args']['summary_name']
        print(F"Summary:", self.summary_name)

        # Get corresponding dataset class
        self.get_dataset()

        # Load datasets
        self.train = self.dataset(params=self.parsed_data, train=True)
        self.valid = self.dataset(params=self.parsed_data, train=False)

        # DataLoader parameters
        self.batch_size = self.parsed_data['model']['args']['batch_size']
        self.num_workers = self.parsed_data['model']['args']['num_workers']
        self.train_dl = DataLoader(self.train, batch_size=self.batch_size, collate_fn=self.train.collate_batch, shuffle=True, num_workers=self.num_workers)
        self.valid_dl = DataLoader(self.valid, batch_size=self.batch_size, collate_fn=self.valid.collate_batch, shuffle=False, num_workers=self.num_workers)

        # Create model
        self.num_classes = self.parsed_data['model']['args']['num_classes']
        self.num_channels = self.parsed_data['model']['args']['num_channels']
        self.threshold  = self.parsed_data['model']['args']['threshold']
        self.lr = self.parsed_data['model']['args']['lr']
        self.num_epochs = self.parsed_data['model']['args']['epochs']
        self.metric = self.parsed_data['model']['args']['metric']
        self.model = rtdetr('rtdetr-x.pt', nc=self.num_classes, input_channels=self.num_channels).to(self.device)

        # Load pre weights if desired
        if pre_weights_path:
            print(f"Using pre_weights from {pre_weights_path}")
            self.model.load(pre_weights_path, show_info=False)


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
    
    
    def train_loop(self):
        """Training loop for the given model"""

        # Optimizer
        #optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        #optimizer = torch.optim.SGD(self.model.parameters(), lr=self.lr, weight_decay=1e-4, momentum=0.9)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        
        # Learning rate scheduler (ReduceLROnPlateau)
        scheduler_ROP = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode = 'max' if self.metric.lower() == 'map' else 'min',
            factor=0.5,
            patience=3,
            min_lr=1e-6
        )

        warm_up_epochs = 3
        scheduler_WU = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.1,  # Start base lr
        end_factor=1.0,    # End at the full base lr
        total_iters=warm_up_epochs  # Number Warmup epochs
        )

        
        # Train the model
        self.model.train(
            train_dataloader=self.train_dl,
            validation_dataloader=self.valid_dl,
            optimizer=optimizer,
            validation_metric=self.metric,
            scheduler_ROP=scheduler_ROP,
            scheduler_WU=scheduler_WU,
            warm_up_epochs=warm_up_epochs,
            num_epochs=self.num_epochs,
            outf=self.saved_outf,
            summary_name=self.summary_name,
            mixed_precision=False # TODO: Giving nan loss sometimes
        )


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Object Detection Model Trainer")
    parser.add_argument(
        "--config", 
        required=True, 
        help="Path to the YAML configuration file (e.g., '../Architectures/hypes_yaml/bev_single_agent.yaml')"
    )
    parser.add_argument(
        "--pre_weights",
        required=False,
        default=None, 
        help="Path to the pretrained model weights (e.g., 'Architectures/runs_server/bev_train_cart_best.pth')"
    )
    return parser.parse_args()


if __name__ == '__main__':
    # Parse command-line arguments
    args = parse_args()

    # Initialize evaluator with YAML configuration and threshold
    trainer = ObjectDetectionTrainer(yaml_file_path=args.config, pre_weights_path=args.pre_weights)

    # Run inference
    trainer.train_loop()