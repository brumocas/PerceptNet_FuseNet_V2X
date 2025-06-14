import math
import torch.nn as nn
import torch
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.nn.modules.block import DFL
from ultralytics.nn.modules.conv import Conv
from ultralytics.utils.torch_utils import initialize_weights
from ultralytics.utils.ops import non_max_suppression
from ultralytics.utils.loss import v8DetectionLoss
from torchmetrics.detection import MeanAveragePrecision
from tqdm import tqdm
from types import SimpleNamespace
from torch.utils.tensorboard import SummaryWriter
from models.utils.feature_extractor_block import FeatureExtractor
from models.utils.bev_encoder_decoder import BEVEncoderDecoder
from models.fusion_model import FusionModel


class yolo(nn.Module):
    """
    YoloV12 model class for model training and model loading
    """
    def __init__(self, name, nic=3, nc=80, max_det=300, input_resolution=640, conf_thres=0.25, iou_thres=0.45, predict=False, extract_features=False, reprojection=False, params=None):
        """
        Init class
        """
        super(yolo, self).__init__()
        self.name = name # Coco pretrained weights
        self.nic = nic # Number of input channels
        self.nc = nc # Number of classes 
        self.max_det = max_det # Number of max detections
        self.reg_max = 16 # For each bounding box regression the model will predict a probability distribution over N possible values for each coordinate, default: 16
        self.no = self.nc + self.reg_max * 4 # Number of outputs
        self.input_resolution = input_resolution # Input resolution
        self.predict = predict # Whether in predict mode or not
        self.conf_thres = conf_thres # Confidence threshold
        self.iou_thres = iou_thres # IOU threshold
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # Device for training
        self.extract_features = extract_features # Whether to extract features or not (NOTE: Only available in FPV architecture)
        self.reprojection = reprojection # Whether to reprojected features to BEV or not
        self.reprojection_loss_criteria = F.l1_loss # Reprojection loss
        self.reprojection_loss_criteria_hyperparam = 50 # Reprojection loss hyperparameter
        self.params = params

        # Name to select COCO pretrained weights
        assert self.name in ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11l.pt", "yolo11x.pt", 
                             "yolo11n.yaml", "yolo11s.yaml", "yolo11m.yaml", "yolo11l.yaml", "yolo11x.yaml", 
                             "yolo12n.pt", "yolo12s.pt", "yolo12m.pt", "yolo12l.pt", "yolo12x.pt", 
                             "yolo12n.yaml", "yolo12s.yaml", "yolo12m.yaml", "yolo12l.yaml", "yolo12x.yaml"], "Select a valid pretrained model or configuration file."

        # Load the model - pretrained *.pt models as well as configuration *.yaml files can be passed
        self.original_model = YOLO(self.name) 
        
        # Load the feature extractor (NOTE: Only available in FPV architecture)
        if self.extract_features:
            #self.feature_extractor = FeatureExtractor(in_channels=4).to(self.device) 
            self.fusion_model = FusionModel(preprocess_params=self.params['preprocess']).to(self.device)

        # Load the BEV compressor model
        if self.reprojection:
            self.bev_reprojection = BEVEncoderDecoder(in_ch=4).to(self.device)

        # Adapt model to the number of input channels
        self.original_model.model.model[0].conv = nn.Conv2d(in_channels=self.nic,
                                                            out_channels=self.original_model.model.model[0].conv.out_channels, 
                                                            kernel_size=self.original_model.model.model[0].conv.kernel_size, 
                                                            stride=self.original_model.model.model[0].conv.stride, 
                                                            padding=self.original_model.model.model[0].conv.padding, 
                                                            bias=self.original_model.model.model[0].conv.bias)
        
        # Adapt model to the number of classes in the dataset
        self.original_model.model.model[-1].nc = self.nc
        self.original_model.model.model[-1].max_det = self.max_det
        self.original_model.model.model[-1].no = self.no
        self.original_model.model.model[-1].reg_max = self.reg_max
        
        # head stride: aligns the scale of predicted bounding boxes and anchor points with the ground-truth boxes and labels
        # self.original_model.model.model[-1].stride = torch.tensor([8., 16., 32.]) # default: tensor([ 8., 16., 32.]) # NOTE: do NOT change
        self.ch = [self.original_model.model.model[:-1][i].cv2.conv.out_channels for i in self.original_model.model.model[-1].f]
        c2, c3 = max((16, self.ch[0] // 4, self.reg_max * 4)), max(self.ch[0], min(self.nc, 100)) # channels

        self.original_model.model.model[-1].cv2 = nn.ModuleList(nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1)) for x in self.ch)
        self.original_model.model.model[-1].cv3 = nn.ModuleList(nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, self.nc, 1)) for x in self.ch) # this differs from the YOLOv10, plus, as the YOLOv10 is an end2end model, YOLOv10 has also one2one_cv2 and one2one_cv3
        self.original_model.model.model[-1].dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

        # NOTE: in this Ultralytics function bias_init(), the resolution 640 is hardcoded as a reference resolution. If a different image resolution is used, 
        # the fixed value of 640 will no longer match the actual input resolution. This mismatch could make the initial bias suboptimal
        # init weights, biases
        for a, b, s in zip(self.original_model.model.model[-1].cv2, self.original_model.model.model[-1].cv3, self.original_model.model.model[-1].stride):
            a[-1].bias.data[:] = 1.0 # default 1.0
            b[-1].bias.data[: self.original_model.model.model[-1].nc] = math.log(5 / self.original_model.model.model[-1].nc / (self.input_resolution / s) ** 2) # default math.log(5 / self.original_model.model.model[-1].nc / (640 / s) ** 2)
        initialize_weights(self.original_model.model.model[-1])

        # Pass model to device
        self.original_model = self.original_model.to(self.device)
        
        # Yolo V8 detection loss weights
        self.original_model.model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
        # Yolo V8 detection loss
        self.loss_criteria = v8DetectionLoss(self.original_model.model, tal_topk=20)
        

    def forward(self, x, embed=None):
        """
        YoloV12 forward pass

        Parameters:
        - x: Input model data tensor
        - batch: Dictionary to handle denoising during training from create_batch_dict function
        """
        # Extract features (NOTE: Only available in FPV architecture)
        if self.extract_features:
            # NOTE: FPV feature extractor
            #x = self.feature_extractor(x)
            x = self.fusion_model(x)
            reprojection_loss = 0
            
        # Compress features (NOTE: Only available in GBEV architecture)
        elif self.reprojection:
            # Split views
            x_bev = x[:, :2, :, :]  # BEV inputs [max, std]
            x_views = x[:, 2:6, :, :]  # Front, Back, Left, Right views

            # BEV reprojection block
            x_bev_reprojected = self.bev_reprojection(x_views)  # Output: (B, 1, H, W)

            # Compute loss against BEV max projection
            reprojection_loss = self.reprojection_loss_criteria(x_bev[:, 0:1, :, :], x_bev_reprojected)
            reprojection_loss = self.reprojection_loss_criteria_hyperparam*reprojection_loss

            # Concatenate for further stages
            x = torch.cat([x_bev, x_bev_reprojected], dim=1)  # Shape: (B, 3, H, W)

        y = []
        
        # YOLO backbone forward pass
        for b in self.original_model.model.model[:-1]: # m_.i, m_.f, m_.type = i, f, t  # attach index, 'from' index, type
            if b.f != -1:  # if not from previous layer
                x = y[b.f] if isinstance(b.f, int) else [x if j == -1 else y[j] for j in b.f] # from earlier layers
            x = b(x) # run
            y.append(x if b.i in self.original_model.model.save else None) # save output

        # YOLO head forward pass
        embed_single = [y[j] for j in self.original_model.model.model[-1].f]
        x = self.original_model.model.model[-1](embed_single) # x[0]: (x1, y1, x2, y2, conf, class)

        if self.predict:
            # NOTE: YOLOv12 post-processing changed, default implementation is optimized for a single image

            # Post-process - x is a list of tensors, one per image in batch
            x = non_max_suppression(x, conf_thres=self.conf_thres, iou_thres=self.iou_thres)

            # Max batch size        
            batch_size = len(x)
            max_detections = max([det.shape[0] for det in x]) if any(det.shape[0] > 0 for det in x) else 1
                    
            # Initialize tensors to hold all detections with padding
            bboxes = torch.zeros((batch_size, max_detections, 4), device=self.device)
            scores = torch.zeros((batch_size, max_detections, 1), device=self.device)
                    
            # Fill tensors with detections
            for i in range(batch_size):
                if len(x[i]) > 0:
                    # Get number of detections for this image
                    num_dets = x[i].shape[0]
                            
                    # Split each detection into bboxes and scores
                    bboxes_i, scores_i = x[i].split([4, x[i].size(-1) - 4], dim=-1)
                    scores_processed_i = scores_i[:, 0].unsqueeze(1)  # Make it (N, 1)
                            
                    # Fill in actual detections
                    bboxes[i, :num_dets, :] = bboxes_i
                    scores[i, :num_dets, :] = scores_processed_i
            
            # Normalize the Bboxes - convert from [x1, y1, x2, y2] to [cx, cy, w, h] in range [0,1]

            # Extract coordinates
            x1, y1, x2, y2 = bboxes[..., 0], bboxes[..., 1], bboxes[..., 2], bboxes[..., 3]
            
            # Convert to center format
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            w = x2 - x1
            h = y2 - y1
            
            # Normalize by image dimensions
            cx = cx / self.input_resolution
            cy = cy / self.input_resolution
            w = w / self.input_resolution
            h = h / self.input_resolution
            
            # Stack back together
            normalized_bboxes = torch.stack([cx, cy, w, h], dim=-1)
            return normalized_bboxes, scores
        else:
            if self.original_model.model.model[-1].training:
                preds = x
            else:
                preds = x[1]
            return preds, reprojection_loss


    def set_trainable(self):
        """
        Set model to train mode.
        """
        self.original_model.model.model[:-1].train()
        for param in self.original_model.model.model[:-1].parameters():
            param.requires_grad = True
        
        self.original_model.model.model[-1].train()
        for param in self.original_model.model.model[-1].parameters():
            param.requires_grad = True


    def set_eval(self):
        """
        Set model to eval mode.
        """
        self.original_model.model.model[:-1].eval()
        for param in self.original_model.model.model[:-1].parameters():
            param.requires_grad = False

        self.original_model.model.model[-1].eval()
        for param in self.original_model.model.model[-1].parameters():
            param.requires_grad = False

    
    @staticmethod
    def create_batch_dict(targets):
        """
        Creates a dictionary used for the loss computation.
        Filters out any all-zero targets.

        Parameters:
        - targets: Batch labels and bboxes 
        """
        batch = {
            "cls": [],          # List of all classes
            "bboxes": [],       # List of all bounding boxes
            "batch_idx": []     # Image index for each bbox
        }

        # Iterate through each batch image
        for i, image_targets in enumerate(targets):
            valid_targets = []
            
            # Filter out all-zero targets
            for target in image_targets:
                if torch.sum(target) > 0:  # Check if target contains non-zero values
                    valid_targets.append(target)
            
            num_bboxes = len(valid_targets)
            for j in range(num_bboxes):
                class_id = valid_targets[j][0].item()
                xc, yc, w, h = list(valid_targets[j][1:])

                batch["cls"].append(class_id)
                batch["bboxes"].append([xc, yc, w, h])
                batch["batch_idx"].append(i)

        # Convert lists to tensors
        batch["cls"] = torch.tensor(batch["cls"], dtype=torch.int64)
        batch["bboxes"] = torch.tensor(batch["bboxes"], dtype=torch.float32)
        batch["batch_idx"] = torch.tensor(batch["batch_idx"], dtype=torch.int64)

        return batch


    def train(self, train_dataloader, validation_dataloader, optimizer, validation_metric='loss', scheduler_ROP=None, scheduler_WU=None, warm_up_epochs = 5, num_epochs=30, outf='runs', summary_name='test_model', mixed_precision=True):
            """
            YoloV12 training loop with validation loss and tqdm progress bar.

            Parameters:
            - train_dataloader: DataLoader for training data
            - validation_dataloader: DataLoader for validation data
            - optimizer: Optimizer (e.g., Adam, SGD, AdamW)
            - validation_metric: Validation metric ('map' or 'loss')
            - scheduler_ROP: ReduceLROnPlateau learning rate scheduler
            - scheduler_WU: Warm Up learning rate scheduler
            - warm_up_epochs: Number of warm up epochs
            - num_epochs: Number of training epochs
            - outf: Output logs folder
            - summary_name: Weights and run summary name
            - mixed_precision: Use mixed precision to save memory while training
            """

            # Variable to save best valid loss value
            best_valid_metric = float('inf') if 'loss' in validation_metric.lower() else float('-inf')

            # Initialize TensorBoard writer
            writer = SummaryWriter(log_dir=f"{outf}/{summary_name}") 

            # Initialize mixed precision scaler for faster training
            scaler = torch.amp.GradScaler(device="cuda" if torch.cuda.is_available() else "cpu")

            for epoch in range(num_epochs):
                total_train_loss = 0  # Track total training loss
                total_train_reprojection_loss = 0 # Track total training reprojection loss

                # Enable training mode
                self.set_trainable()
                self.predict = False 

                # Training Loop with tqdm progress bar
                train_loader = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{num_epochs} [Training]", leave=True)
                for batch_idx, batch in enumerate(train_loader):
                    images, targets = list(batch['ego'].values())[:2]

                    # Move images and targets to GPU
                    images = torch.stack([img.to(self.device).float() for img in images])
                    
                    # Convert target list into a batch dictionary and move to device
                    target_dict = self.create_batch_dict(targets)
                    for key, value in target_dict.items():
                            target_dict[key] = value.to(self.device)
                    
                    # Clear gradients for correct computation
                    optimizer.zero_grad()

                    # Forward pass with mixed precision 
                    with torch.amp.autocast(device_type="cuda" if torch.cuda.is_available() else "cpu", enabled=mixed_precision):
                        preds, reprojection_loss = self.forward(images)

                        # Compute loss
                        loss = self.loss_criteria(preds, target_dict)
                        loss = loss[0] + reprojection_loss  # Sum individual loss components

                    # Backward pass with gradient scaling
                    scaler.scale(loss).backward()
                    torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=0.1)  # Clip gradients
                    scaler.step(optimizer)
                    scaler.update()

                    # Accumulate total loss
                    total_train_loss += loss.item()
                    # Reprojection loss
                    total_train_reprojection_loss += reprojection_loss

                    # Update tqdm progress bar with loss
                    train_loader.set_postfix(loss=loss.item())

                # Compute average training loss
                avg_train_loss = total_train_loss / train_dataloader.__len__()
                avg_train_reprojection_loss = total_train_reprojection_loss / train_dataloader.__len__()

                # Run validation step
                avg_valid_metric = self.validate(validation_dataloader, validation_metric)  # Calls validation function
        
                # Print losses for the epoch
                if self.reprojection:
                    print(f"Train Loss: {avg_train_loss:.4f} | Train Reproj Loss: {avg_train_reprojection_loss:.4f} | Val Metric: {avg_valid_metric:.4f}")
                else:
                    print(f"Train Loss: {avg_train_loss:.4f} | Val Metric: {avg_valid_metric:.4f}")

                # Adjust learning rate based on validation loss
                if scheduler_ROP:
                    if warm_up_epochs < epoch:
                        scheduler_ROP.step(avg_valid_metric) # If using reducelronplateau
                        print("ROP learning rate:", scheduler_ROP.get_last_lr())

                # Adjust learning rate based on the warm up
                if scheduler_WU:
                    if warm_up_epochs >= epoch:
                        scheduler_WU.step() # If using warm up
                        print("WU learning rate:", scheduler_WU.get_last_lr())

                # Log metrics to TensorBoard
                writer.add_scalar("Loss/Train", avg_train_loss, epoch)
                writer.add_scalar("Loss/Metric", avg_valid_metric, epoch)

                # Save best metric model
                if validation_metric == 'loss':
                    # Save model with the best validation loss
                    if avg_valid_metric < best_valid_metric:
                        print("Best model saved :)")
                        best_valid_metric = avg_valid_metric
                        save_path = f'{outf}/{summary_name}.pth'
                        torch.save({
                            'epoch': epoch+1,
                            'model_state_dict': self.state_dict(),
                            'optimizer_name' : optimizer.__class__.__name__,
                            'best_valid_metric': best_valid_metric,
                        }, save_path)
                elif validation_metric == 'map':
                    # Save model with best MAP
                    if avg_valid_metric > best_valid_metric:
                        print("Best model saved :)")
                        best_valid_metric = avg_valid_metric
                        save_path = f'{outf}/{summary_name}.pth'
                        torch.save({
                            'epoch': epoch+1,
                            'model_state_dict': self.state_dict(),
                            'optimizer_name' : optimizer.__class__.__name__,
                            'best_valid_metric': best_valid_metric,
                        }, save_path)


    def validate(self, validation_dataloader, validation_metric):
        """
        Runs validation loop and returns average validation metric

        Parameters:
        - validation_dataloader: DataLoader for validation data
        - validation_metric: Validation metric ('map' or 'loss')

        Returns:
        - avg_val_metric: Average validation metric for the epoch
        """
        if validation_metric == 'loss':
            avg_valid_metric = self.validate_loss(validation_dataloader)
        elif validation_metric == 'map':
            avg_valid_metric = self.validate_map(validation_dataloader)
        return avg_valid_metric


    def validate_loss(self, validation_dataloader):
        """
        Runs validation loop and returns average validation loss.

        Parameters:
        - validation_dataloader: DataLoader for validation data

        Returns:
        - avg_val_loss: Average validation loss for the epoch
        """
        self.set_eval()  # Set model to evaluation mode
        total_val_loss = 0

        with torch.no_grad():  # Disable gradient calculation
            for batch_idx, batch in enumerate(validation_dataloader):
                images, targets = list(batch['ego'].values())[:2]

                # Move data to GPU
                images = torch.stack([img.to(self.device).float() for img in images])

                # Convert target list into a batch dictionary and move to device
                target_dict = self.create_batch_dict(targets)
                for key, value in target_dict.items():
                        target_dict[key] = value.to(self.device)
                
                # Forward pass
                preds, reprojection_loss = self.forward(images)

                # Compute loss
                loss = self.loss_criteria(preds, target_dict)
                loss = loss[0] + reprojection_loss  # Sum individual loss components

                total_val_loss += loss.item()

        # Compute average validation loss
        avg_val_loss = total_val_loss / validation_dataloader.__len__()
        return avg_val_loss
    

    def validate_map(self, validation_dataloader):
        """
        Runs validation loop and returns Mean Average Precision (map) at avg 0.5 with 0.25 threshold.
        
        Args:
            validation_dataloader (DataLoader): Validation dataloader containing images and ground truth annotations.
            
        Returns:
            result: Validation metrics (avg mAP at 0.5).
        """

        metric = MeanAveragePrecision(box_format="cxcywh", iou_thresholds=[0.5])

        # Set the model to evaluation mode
        self.set_eval()  
        self.predict = True
        num_samples = 0
        
        with torch.no_grad():  # Disable gradient computation
            #for batch in tqdm(validation_dataloader, desc="Validating"):  # Add progress bar
            for batch in validation_dataloader:
                #print("Loaded data...")
                inputs, labels = list(batch['ego'].values())[:2]

                # Move inputs and ground truths to the device
                inputs = inputs.to(self.device).float()
                gts = labels.to(self.device)

                # Forward pass
                bboxes, scores = self.forward(inputs)

                # Ensure scores are tensor of type float
                scores = scores.float()
                
                # Filter predictions based on threshold
                mask = scores > self.conf_thres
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

                # Make sure preds and gts_processed have the same length
                assert len(preds) == len(gts_processed), f"Mismatch between predictions ({len(preds)}) and ground truths ({len(gts_processed)})"

                # Update metrics
                metric.update(preds, gts_processed)
                num_samples += len(inputs)
        
        # Compute evaluation metrics
        results = metric.compute()
        return results['map']
    
    
    def load(self, weight_path, show_info=True):
        """
        RT-DETR saved model loading

        Parameters:
        - weight_path: Path for the saved weights
        """

        # Load your checkpoint
        checkpoint = torch.load(f'{weight_path}')

        # Load model
        self.load_state_dict(checkpoint['model_state_dict'])

        # Show model info
        if show_info is True:
            # Model number of epochs
            print("Best epoch:", checkpoint['epoch'])

            # Model best validation metric
            print("Best validation metric:", checkpoint['best_valid_metric'])

            # Model optimizer
            print ("Optimizer:",checkpoint['optimizer_name'])

            # Model number of parameters
            total_params = sum(v.numel() for k, v in checkpoint['model_state_dict'].items())
            # Model number of parameters in Millions
            print("Total parameters (M):", total_params/1e6, "\n")