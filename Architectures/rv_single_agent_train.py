import ultralytics
import torch
import torch.optim as optim
import cv2

from torch.utils.data import Dataset, DataLoader
from models.rtdetr import rtdetr
from ultralytics.models.utils.loss import RTDETRDetectionLoss
from data_utils.datasets.rvsingleagentdataset import RvSingleAgentDataset
from hypes_yaml.yaml_utils import *

"""
 Train 1

 Params:
    interpolate: False
    Input = 2x64x1024
"""

# Path to the YAML file
yaml_file_path = "../Architectures/hypes_yaml/rv_single_agent.yaml"

# Parse the YAML file
parsed_data = load_yaml(yaml_file_path)

# Setup training device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load datasets
train = RvSingleAgentDataset(params=parsed_data, train=True)
valid = RvSingleAgentDataset(params=parsed_data, train=False)

# Configure dataloaders
BATCH_SIZE = 2
train_dl = DataLoader(train, batch_size=BATCH_SIZE, collate_fn=train.collate_batch)
valid_dl = DataLoader(valid, batch_size=BATCH_SIZE, collate_fn=train.collate_batch)

# Model
NUM_CLASSES = 1
NUM_CHANNELS= 2
rtdetr_model = rtdetr('rtdetr-x.pt', nc=NUM_CLASSES, input_channels=NUM_CHANNELS).to(device)

# Loss
rtdetr_loss = RTDETRDetectionLoss(nc=NUM_CLASSES, use_vfl=True).to(device) # by default aux_loss=True, therefore losses at each decoder layer are calculated

# Optimizer
# TODO: Not working with Adam optimizer ...
#optimizer = optim.Adam(rtdetr_model.parameters(), lr=1e-4)
LR = 1e-4 
optimizer = torch.optim.AdamW(rtdetr_model.parameters(), lr=LR)

# Learning rate scheduler
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,
    patience=2,
    verbose=True
)

# Training loop
OUTF= 'runs/'
SUMMARY_NAME = 'train1'
NUM_EPOCHS = 1
print(SUMMARY_NAME, "....")
rtdetr_model.train(
    train_dataloader=train_dl,
    validation_dataloader=valid_dl,
    optimizer=optimizer,
    scheduler=scheduler,
    num_epochs=NUM_EPOCHS,
    outf=OUTF,
    summary_name=SUMMARY_NAME
)


"""
 Train 2
 
 Params:
    interpolate: True
    Input = 2x64x1024
"""

# Adjust configs
parsed_data['preprocess']['interpolate'] = True

# Model
NUM_CLASSES = 1
NUM_CHANNELS= 2
rtdetr_model = rtdetr('rtdetr-x.pt', nc=NUM_CLASSES, input_channels=NUM_CHANNELS).to(device)

# Loss
rtdetr_loss = RTDETRDetectionLoss(nc=NUM_CLASSES, use_vfl=True).to(device) # by default aux_loss=True, therefore losses at each decoder layer are calculated

# Optimizer
# TODO: Not working with Adam optimizer ...
#optimizer = optim.Adam(rtdetr_model.parameters(), lr=1e-4) 
LR = 1e-4
optimizer = torch.optim.AdamW(rtdetr_model.parameters(), lr=LR)

# Learning rate scheduler
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,
    patience=2,
    verbose=True
)

# Training loop
OUTF= 'runs/'
SUMMARY_NAME = 'train2'
NUM_EPOCHS = 1
print("\n\n")
print(SUMMARY_NAME, "....")
rtdetr_model.train(
    train_dataloader=train_dl,
    validation_dataloader=valid_dl,
    optimizer=optimizer,
    scheduler=scheduler,
    num_epochs=NUM_EPOCHS,
    outf=OUTF,
    summary_name=SUMMARY_NAME
)