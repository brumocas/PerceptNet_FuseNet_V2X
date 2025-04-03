import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2

from rfdetr import RFDETRBase

class rfdetr(nn.Module):
    """
    RF-DETR model class for model training and model loading
    """
    def __init__(self, name=None, nc=80, nd=100, nq=300, input_channels=3, predict=False):
        """
        Init class
        """
        super().__init__()
        self.name = name  # Model name or configuration file
        self.nc = nc  # Number of classes (default: 80 for COCO dataset)
        self.nd = nd  # Number of denoising queries (default: 100)
        self.nq = nq  # Number of object queries (default: 300)
        self.input_channels = input_channels  # Input image channels (default: 3 for RGB)
        self.predict = predict  # Whether the model is in prediction mode
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # Available device for training
        #self.loss_criteria = RTDETRDetectionLoss(nc=self.nc, use_vfl=True).to(self.device)

        # Ensure the provided model name is valid
        """
        assert self.name in [
            "rtdetr-l.pt", "rtdetr-x.pt", "rtdetr-l.yaml", "rtdetr-x.yaml",
            "rtdetr-resnet50.yaml", "rtdetr-resnet101.yaml"
        ], "Select a valid pretrained model or configuration file.""
        """
        
        # Load the original RT-DETR model (can be either a .pt model or a .yaml config)
        self.original_model = RFDETRBase()

rf = rfdetr()
print(rf.original_model.model.model)