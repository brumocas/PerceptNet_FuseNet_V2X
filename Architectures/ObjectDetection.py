import torch
import random
import numpy as np

from torch.utils.data import DataLoader
from models.rtdetr_model import rtdetr
from models.yolov12_model import yolo
from data_utils.datasets.rvsingleagentdataset import RvSingleAgentDataset
from data_utils.datasets.tpvsingleagentdataset import TPVSingleAgentDataset
from data_utils.datasets.bevsingleagentdataset import BEVSingleAgentDataset
from data_utils.datasets.tpvearlyfusiondataset import TPVEarlyFusionDataset
from data_utils.datasets.fpvsingleagentdataset import FPVSingleAgentDataset
from data_utils.datasets.fpvearlyfusiondataset import FPVEarlyFusionDataset
from data_utils.datasets.gbevsingleagentdataset import GBEVSingleAgentDataset
from data_utils.datasets.gbevearlyfusiondataset import GBEVEarlyFusionDataset
from data_utils.datasets.fbevsingleagentdataset import FBEVSingleAgentDataset
from data_utils.datasets.fbevearlyfusiondataset import FBEVEarlyFusionDataset
from data_utils.datasets.hpvsingleagentdataset import HPVSingleAgentDataset
from data_utils.datasets.hpvearlyfusiondataset import HPVEarlyFusionDataset
from data_utils.datasets.PerceptNetearlyfusiondataset import PerceptNetEarlyFusionDataset
from data_utils.datasets.PerceptNetsingleagentdataset import PerceptNetSingleAgentDataset
from hypes_yaml.yaml_utils import load_yaml


class ObjectDetectionClass(object):
    """
    ObjectDetectionTrainer for multiple datasets and multiple detection models
    """
    def __init__(self, yaml_file_path, weights_path=None):
        self.yaml_file_path = yaml_file_path  # Load config file

        # Set Device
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

        # Get corresponding dataset class
        self.get_dataset()

        # Modality Name
        print(f"Modality:", self.parsed_data['modality'])

        # Model Name
        self.model_name = self.parsed_data['model']['name']
        print(F"Model:", self.model_name)

        # Summary Name
        self.summary_name = self.parsed_data['model']['args']['summary_name']
        print(F"Summary:", self.summary_name, "\n")

        # Extracting Features
        try:
            self.extract_features = self.parsed_data['model']['args']['extract_features']
        except:
            self.extract_features = False

        # BEV Compressor
        try:
            self.bev_compressor = self.parsed_data['model']['args']['bev_compressor']
        except:
            self.bev_compressor = False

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
        self.metric = self.parsed_data['model']['args']['metric']

        # Get corresponding model class
        self.get_model()

        # Load weights
        self.weights_path=weights_path
        # Load weights if desired
        if self.weights_path:
            print(f"Using weights from {self.weights_path}")
            self.model.load(self.weights_path, show_info=True)
    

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
        elif self.name == "fpv_early_fusion":
            self.dataset = FPVEarlyFusionDataset
        elif self.name == "gbev_single_agent":
            self.dataset = GBEVSingleAgentDataset
        elif self.name == "gbev_early_fusion":
            self.dataset = GBEVEarlyFusionDataset
        elif self.name == "fbev_single_agent":
            self.dataset = FBEVSingleAgentDataset
        elif self.name == "fbev_early_fusion":
            self.dataset = FBEVEarlyFusionDataset
        elif self.name == "hpv_single_agent":
            self.dataset = HPVSingleAgentDataset
        elif self.name == "hpv_early_fusion":
            self.dataset = HPVEarlyFusionDataset
        elif self.name == "PerceptNet_single_agent":
            self.dataset = PerceptNetSingleAgentDataset
        elif self.name == "PerceptNet_early_fusion":
            self.dataset = PerceptNetEarlyFusionDataset
        else:
            raise ValueError(f"Unsupported dataset name: {self.name}")
    
    
    def get_model(self):
        """Set model based on model name."""
        if self.model_name == 'RT-DETR':
            self.model = rtdetr('rtdetr-x.pt', nc=self.num_classes, input_channels=self.num_channels, conf_thres=self.threshold, extract_features=self.extract_features, bev_compressor=self.bev_compressor).to(self.device)
        elif self.model_name == 'Yolo12':
            width = self.parsed_data['preprocess']['args']['width']
            height = self.parsed_data['preprocess']['args']['height']
            if width != height:
                print("Yolo12 only works for square inputs")
                exit()
            # NOTE: Using the largest version
            self.model = yolo(name='yolo12x.pt', nic=self.num_channels, nc=self.num_classes, conf_thres=self.threshold, input_resolution=width, extract_features=self.extract_features).to(self.device)
        elif self.model_name == 'Yolo11':
            width = self.parsed_data['preprocess']['args']['width']
            height = self.parsed_data['preprocess']['args']['height']
            if width != height:
                print("Yolo11 only works for square inputs")
                exit()
            # NOTE: Using the largest version
            self.model = yolo(name='yolo11x.pt', nic=self.num_channels, nc=self.num_classes, conf_thres=self.threshold, input_resolution=width, extract_features=self.extract_features).to(self.device)