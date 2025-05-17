import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2

from rfdetr import RFDETRBase
from rfdetr import RFDETRLarge
from ultralytics.models.utils.loss import RTDETRDetectionLoss

class rfdetr(nn.Module):
    """
    RF-DETR model class for model training and model loading
    """
    def __init__(self, name=None, input_channels=3, input_resolution=574, num_classes=1, predict=False):
        """
        Init class
        """
        super().__init__()
        self.name = name  # Model name or configuration file
        self.input_channels = input_channels  # Input image channels 
        self.input_resolution = input_resolution # Input image resolution (multiple of 14)
        self.num_classes = num_classes # Number of classes 
        self.predict = predict  # Whether the model is in prediction mode
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # Available device for training
        print(self.device)
        
        # Load the original RF-DETR model
        self.original_model = RFDETRBase()

        #self.original_model = RFDETRLarge()
        
        # Change input resolution
        #self.original_model.model.resolution = self.input_resolution

        # Print model
        print(self.original_model.model.model)

        #Print model criterion
        print(self.original_model.model.criterion)

        # Model postprocessor
        print(self.original_model.model.postprocessors)


    def forward(self, x):
        """
        Forward pass of the model
        Args:
            x (torch.Tensor): Input tensor of shape [batch_size, 3, height, width]
        Returns:
            dict: Dictionary containing model predictions
        """
        # Ensure input is on the correct device
        x = x.to(self.device)
        
        # Get original dimensions for later scaling back
        _, _, h, w = x.shape
        
        # Forward pass through the original model
        with torch.no_grad() if self.predict else torch.enable_grad():
            # Resize to the model's expected resolution
            x = F.interpolate(x, size=(self.original_model.model.resolution, self.original_model.model.resolution),
                            mode='bilinear', align_corners=False)
            
            # Forward through the model
            predictions = self.original_model.model.model(x)
            
            # Post-process predictions if in predict mode
            if self.predict:
                results = self.original_model.model.postprocessors["bbox"](
                    predictions, 
                    target_sizes=torch.tensor([[h, w] for _ in range(x.shape[0])], device=self.device)
                )
                return results
            
            return predictions


    def set_trainable(self):
        """
        Set the model to training mode and enable gradients
        """
        self.predict = False
        self.train()
        self.original_model.model.model.train()
        
        # Enable gradients for all parameters
        for param in self.original_model.model.model.parameters():
            param.requires_grad = True

    def set_eval(self):
        """
        Set the model to evaluation mode and disable gradients
        """
        self.predict = True
        self.eval()
        self.original_model.model.model.eval()
        
        # Disable gradients for all parameters
        for param in self.original_model.model.model.parameters():
            param.requires_grad = False


if __name__ == "__main__":
    # RF-DETR
    rf = rfdetr()

    """
    # Forward pass
    rf.set_eval()  # Set to evaluation mode for testing

    # Create a test input tensor
    # Assuming the model expects RGB images with pixel values in [0, 1]
    # Create a batch of 2 images, each 640x640 with 3 channels (RGB)
    batch_size = 2
    test_input = torch.rand(batch_size, 3, 640, 640, dtype=torch.float32)

    # Move input to the same device as the model
    test_input = test_input.to(rf.device)

    outputs = rf.forward(test_input)

    # Print information about the outputs
    if isinstance(outputs, dict):
        print("\nOutput type: dict")
        print("Keys:", list(outputs.keys()))
        for key, value in outputs.items():
            if isinstance(value, torch.Tensor):
                print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
            else:
                print(f"  {key}: type={type(value)}")
    else:
        print(f"\nOutput type: {type(outputs)}")
        
        if isinstance(outputs, list):
            print(f"List length: {len(outputs)}")
            print(f"First element type: {type(outputs[0])}")
            if len(outputs) > 0 and isinstance(outputs[0], dict):
                print(f"First element keys: {list(outputs[0].keys())}")

    print(outputs)
    """