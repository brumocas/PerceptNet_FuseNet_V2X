# -*- coding: utf-8 -*-
# Author: Bruno Costa <up202004966@fe.up.pt>

import torch
import random
import numpy as np
import os
import argparse  # Added argparse for command-line argument parsing

from ObjectDetection import ObjectDetectionClass

class ObjectDetectionTrainer(ObjectDetectionClass):
    """
    ObjectDetectionTrainer for multiple datasets and multiple detection models
    """
    def __init__(self, yaml_file_path, pre_weights_path=None):
        super(ObjectDetectionTrainer, self).__init__(yaml_file_path, weights_path=pre_weights_path)  # Call parent's __init__ method
        self.warm_up_epochs=3 # Warmup epochs for LR WarmUp
        #self.optimizer=torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-4) # Adam optimizer
        #self.optimizer=torch.optim.SGD(self.model.parameters(), lr=self.lr, weight_decay=1e-4, momentum=0.9) # SGD optimizer
        self.optimizer=torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)  # AdamW optimizer

        # Learning rate scheduler (ReduceLROnPlateau)
        self.scheduler_ROP = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode = 'max' if self.metric.lower() == 'map' else 'min',
            factor=0.5,
            patience=3,
            min_lr=1e-5
        )

        # Learning rate WarmUp (LinearLR)
        self.scheduler_WU = torch.optim.lr_scheduler.LinearLR(
        self.optimizer,
        start_factor=0.5, 
        end_factor=1.0,    
        total_iters=self.warm_up_epochs  
        )


    def train_loop(self):
        """Training loop for the given model"""
        # Train model
        self.model.train(
            train_dataloader=self.train_dl,
            validation_dataloader=self.valid_dl,
            optimizer=self.optimizer,
            validation_metric=self.metric,
            scheduler_ROP=self.scheduler_ROP,
            scheduler_WU=self.scheduler_WU,
            warm_up_epochs = self.warm_up_epochs,
            num_epochs=self.num_epochs,
            outf=self.saved_outf,
            summary_name=self.summary_name,
            #mixed_precision=False # TODO: Giving nan loss sometimes
            mixed_precision=False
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