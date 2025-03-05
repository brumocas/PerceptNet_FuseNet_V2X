import ultralytics
import torch
import torch.optim as optim
import random

from torch.utils.data import Dataset, DataLoader
from models.rtdetr import rtdetr
from ultralytics.models.utils.loss import RTDETRDetectionLoss
from data_utils.datasets.rvsingleagentdataset import RvSingleAgentDataset
from hypes_yaml.yaml_utils import *

# Params
NUM_CLASSES = 1
NUM_CHANNELS= 2
BATCH_SIZE = 2 # 128 in the server
NUM_WORKERS = 8 # 16 in the server
SEED = 42
LR = 1e-4
OUTF= 'runs/'
NUM_EPOCHS = 1


def define_seed():
    """
    Define random seed
    """
    # For Python's built-in random module
    random.seed(SEED)

    # For NumPy
    np.random.seed(SEED)

    # For PyTorch (CPU)
    torch.manual_seed(SEED)

    # For PyTorch (GPU)
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def train_loop(train_dl, valid_dl, summary_name='test'):
    """
    Train the model
    """

    # Model
    rtdetr_model = rtdetr('rtdetr-x.pt', nc=NUM_CLASSES, input_channels=NUM_CHANNELS).to(device)
    
    # Optimizer
    #optimizer = torch.optim.Adam(rtdetr_model.parameters(), lr=LR, weight_decay=1e-3)
    #optimizer = torch.optim.AdamW(rtdetr_model.parameters(), lr=LR, weight_decay=1e-3)
    optimizer = torch.optim.SGD(rtdetr_model.parameters(), lr=LR, weight_decay=1e-3, momentum=0.9)

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=3,
        verbose=True
    )

    # Train the model
    rtdetr_model.train(
        train_dataloader=train_dl,
        validation_dataloader=valid_dl,
        optimizer=optimizer,
        scheduler=scheduler,
        num_epochs=NUM_EPOCHS,
        outf=OUTF,
        summary_name=summary_name
    )


if __name__ == '__main__':
    # Setup training device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Define seed
    define_seed()

    # Path to the YAML file
    yaml_file_path = "../Architectures/hypes_yaml/rv_single_agent.yaml"

    # Parse the YAML file
    parsed_data = load_yaml(yaml_file_path)

    #-----------------------------------Train1------------------------------#
    # With no interpolation

    # Change parsed_data
    parsed_data['preprocess']['interpolated'] = False

    # Load datasets
    print("Loading datasets ...")
    train = RvSingleAgentDataset(params=parsed_data, train=True)
    valid = RvSingleAgentDataset(params=parsed_data, train=False)

    # Configure dataloaders
    print("Creating dataloaders ...")
    train_dl = DataLoader(train, batch_size=BATCH_SIZE, collate_fn=train.collate_batch, shuffle=True, num_workers=NUM_WORKERS)
    valid_dl = DataLoader(valid, batch_size=BATCH_SIZE, collate_fn=train.collate_batch, shuffle=False, num_workers=NUM_WORKERS)

    # Train
    print("Starting rv_train ...")
    train_loop(train_dl, valid_dl, summary_name='rv_train')

    
    #-----------------------------------Train2------------------------------#
    # With interpolation

    # Change parsed_data
    parsed_data['preprocess']['interpolated'] = True

    # Load datasets
    print("Loading datasets ...")
    train = RvSingleAgentDataset(params=parsed_data, train=True)
    valid = RvSingleAgentDataset(params=parsed_data, train=False)

    # Configure dataloaders
    print("Creating dataloaders ...")
    train_dl = DataLoader(train, batch_size=BATCH_SIZE, collate_fn=train.collate_batch, shuffle=True, num_workers=NUM_WORKERS)
    valid_dl = DataLoader(valid, batch_size=BATCH_SIZE, collate_fn=train.collate_batch, shuffle=False, num_workers=NUM_WORKERS)

    # Train
    print("Starting rv_train_interpolated ...")
    train_loop(train_dl, valid_dl, summary_name='rv_train_interpolated')