import ultralytics
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import RTDETR
from ultralytics.models.utils.loss import RTDETRDetectionLoss
from torchmetrics.detection import MeanAveragePrecision
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from models.utils.feature_extractor_block import FeatureExtractor
from models.utils.bev_encoder_decoder import BEVEncoderDecoder
from models.fusion_model import FusionModel


class rtdetr(nn.Module):
    """
    RT-DETR model class for model training and model loading
    """
    def __init__(self, name, nc=80, nd=100, nq=300, input_channels=3, conf_thres=0.25, predict=False, extract_features=False, reprojection=False, params=None):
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
        self.conf_thres = conf_thres  # Confidence threshold for predictions
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # Available device for training
        self.extract_features = extract_features # Whether to extract features or not
        self.reprojection = reprojection # Whether to reprojected features to BEV or not
        self.loss_criteria = RTDETRDetectionLoss(nc=self.nc, use_vfl=True).to(self.device) # RT-DETR loss
        self.reprojection_loss_criteria = F.l1_loss # Reprojection loss
        self.reprojection_loss_criteria_hyperparam = 50 # Reprojection loss hyperparameter
        self.params = params

        # Ensure the provided model name is valid
        assert self.name in [
            "rtdetr-l.pt", "rtdetr-x.pt", "rtdetr-l.yaml", "rtdetr-x.yaml",
            "rtdetr-resnet50.yaml", "rtdetr-resnet101.yaml"
        ], "Select a valid pretrained model or configuration file."
        
        # Load the feature extractor
        if self.extract_features:
            #self.feature_extractor = FeatureExtractor(in_channels=4).to(self.device)
            self.fusion_model = FusionModel(preprocess_params=self.params['preprocess']).to(self.device)

        # Load the BEV compressor model
        if self.reprojection:
            self.bev_reprojection = BEVEncoderDecoder(in_ch=4).to(self.device)

        # Load the original RT-DETR model (can be either a .pt model or a .yaml config)
        self.original_model = RTDETR(self.name)

        # Split the model into backbone (feature extractor) and head (detector)
        self.rtdetr_backbone = self.original_model.model.model[:-1]  # All layers except the last one
        self.rtdetr_head = self.original_model.model.model[-1]  # The last layer (detection head)

        # Adjust the input layer of the backbone to match the input channels
        self.rtdetr_backbone[0].stem1.conv = nn.Conv2d(
            self.input_channels, 32, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False
        )

        # Set parameters for the detection head
        self.rtdetr_head.nc = self.nc  # Update the number of object classes
        self.rtdetr_head.num_denoising = self.nd  # Update number of denoising queries
        self.rtdetr_head.num_queries = self.nq  # Update number of object queries
        
        # Define embeddings and layers for classification and scoring
        self.rtdetr_head.denoising_class_embed = nn.Embedding(self.nc, 256)  # Embedding for denoising classes
        self.rtdetr_head.enc_score_head = nn.Linear(256, self.nc, bias=True)  # Encoder score head (classification)
        self.rtdetr_head.dec_score_head = nn.ModuleList([
            nn.Linear(256, self.nc, bias=True) for _ in range(6)  # 6 decoder layers, each with a classification head
        ])


    def forward(self, x, batch=None):
        """
        RT.DETR forward pass

        Parameters:
        - x: Input model data tensor
        - batch: Dictionary to handle denoising during training from create_batch_dict function
        """

        reprojection_loss = 0
        # Extract features (NOTE: Only available in FPV architecture)
        if self.extract_features:
            # NOTE: FPV feature extractor
            #x = self.feature_extractor(x)
            x = self.fusion_model(x)
            
            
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
        
        # Forward pass through RT-DETR Backbone
        for b in self.rtdetr_backbone:  
            if b.f != -1:  # If not from the previous layer
                # Get the input from the earlier layer(s)
                x = y[b.f] if isinstance(b.f, int) else [x if j == -1 else y[j] for j in b.f]  
            x = b(x)  # Process through  the layer
            y.append(x if b.i in self.original_model.model.save else None)  # Save output if needed

        # Forward pass through RT-DETR Head
        x = self.rtdetr_head([y[j] for j in self.rtdetr_head.f], batch)  # Use selected feature maps

        if self.predict:
            # If in prediction mode, split the output into bounding boxes and confidence scores
            bboxes, scores = x[0].split((4, x[0].size(-1) - 4), dim=-1)
            return bboxes, scores
        else:
            # If in training/evaluation mode, extract the decoder and encoder outputs
            dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta = x if self.rtdetr_head.training else x[1]

            # Process denoising outputs if available
            if dn_meta is None:
                dn_bboxes, dn_scores = None, None
            else:
                dn_bboxes, dec_bboxes = torch.split(dec_bboxes, dn_meta["dn_num_split"], dim=2)
                dn_scores, dec_scores = torch.split(dec_scores, dn_meta["dn_num_split"], dim=2)

            # Combine encoder and decoder outputs for final prediction
            dec_bboxes = torch.cat([enc_bboxes.unsqueeze(0), dec_bboxes])  # Shape: (7, batch_size, 300, 4)
            dec_scores = torch.cat([enc_scores.unsqueeze(0), dec_scores])  # Shape: (7, batch_size, 300, nc)

            return dec_bboxes, dec_scores, dn_bboxes, dn_scores, dn_meta, reprojection_loss


    def set_trainable(self, freezebn=False):
        """
        Set model to train mode, with the option to freeze batch normalization layers.

        Parameters:
        - freezebn: Parameter to handle batch normalization layers freezing
        """
        self.rtdetr_backbone.train()
        for module in self.rtdetr_backbone.modules():
            if isinstance(module, nn.BatchNorm2d):  # If module is batch normalization
                for param in module.parameters():
                    param.requires_grad = not freezebn  # Freeze if freezebn is True
            else:
                for param in module.parameters():
                    param.requires_grad = True  # Keep gradients enabled

        self.rtdetr_head.train()
        for module in self.rtdetr_head.modules():
            if isinstance(module, nn.BatchNorm2d):  # Same logic for detection head
                for param in module.parameters():
                    param.requires_grad = not freezebn
            else:
                for param in module.parameters():
                    param.requires_grad = True


    def set_eval(self):
        """
        Set model to evaluation mode by disabling gradients.
        """
        self.rtdetr_backbone.eval()
        for param in self.rtdetr_backbone.parameters():
            param.requires_grad = False  # Freeze all parameters

        self.rtdetr_head.eval()
        for param in self.rtdetr_head.parameters():
            param.requires_grad = False  # Freeze all parameters


    @staticmethod
    def create_batch_dict(targets):
        """
        Creates a dictionary used for the denoising during training.
        Filters out any all-zero targets.

        Parameters:
        - targets: Batch labels and bboxes 
        """
        batch = {
            "cls": [],          # List of all classes
            "bboxes": [],       # List of all bounding boxes
            "gt_groups": [],    # Number of bboxes per image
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
            batch["gt_groups"].append(num_bboxes)

            for j in range(num_bboxes):
                class_id = valid_targets[j][0].item()
                xc, yc, w, h = list(valid_targets[j][1:])

                batch["cls"].append(class_id)
                batch["bboxes"].append([xc, yc, w, h])
                batch["batch_idx"].append(i)

        # Convert lists to tensors
        batch["cls"] = torch.tensor(batch["cls"], dtype=torch.int64)
        batch["bboxes"] = torch.tensor(batch["bboxes"], dtype=torch.float32)
        #batch["gt_groups"] = torch.tensor(batch["gt_groups"], dtype=torch.int64)
        batch["batch_idx"] = torch.tensor(batch["batch_idx"], dtype=torch.int64)

        return batch


    def train(self, train_dataloader, validation_dataloader, optimizer, validation_metric='loss', scheduler_ROP=None, scheduler_WU=None, warm_up_epochs = 5, num_epochs=30, outf='runs', summary_name='test_model', mixed_precision=True):
        """
        RT-DETR training loop with validation loss and tqdm progress bar.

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
            total_train_reprojection_loss = 0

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
                    if key != "gt_groups":  # Exclude ground-truth group info
                        target_dict[key] = value.to(self.device)
                
                # Clear gradients for correct computation
                optimizer.zero_grad()

                # Forward pass with mixed precision 
                with torch.amp.autocast(device_type="cuda" if torch.cuda.is_available() else "cpu", enabled=mixed_precision):
                    dec_bboxes, dec_scores, dn_bboxes, dn_scores, dn_meta, reprojection_loss = self.forward(images, target_dict)

                    # Compute loss
                    preds = (dec_bboxes, dec_scores)
                    loss = self.loss_criteria(preds, target_dict, dn_bboxes, dn_scores, dn_meta)
                    loss = sum(loss.values()) + reprojection_loss   # Sum individual loss components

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
                target_dict = self.create_batch_dict(targets)
                for key, value in target_dict.items():
                    if key != "gt_groups":
                        target_dict[key] = value.to(self.device)

                # Forward pass
                dec_bboxes, dec_scores, _, _, _, _ = self.forward(images, target_dict)

                # Compute loss
                preds = (dec_bboxes, dec_scores)
                loss = self.loss_criteria(preds, target_dict, None, None, None)  # Pass None for optional params
                loss = sum(loss.values())

                total_val_loss += loss.item()

        # Compute average validation loss
        avg_val_loss = total_val_loss / validation_dataloader.__len__()
        return avg_val_loss
    

    def validate_map(self, validation_dataloader):
        """
        Runs validation loop and returns Mean Average Precision (map) at avg 0.5, 0.7, 0.75 with 0.25 threshold.
        
        Args:
            validation_dataloader (DataLoader): Validation dataloader containing images and ground truth annotations.
            
        Returns:
            result: Validation metrics (avg mAP at 0.5, 0.7, 0.75).
        """
        #metric = MeanAveragePrecision(box_format="cxcywh", iou_thresholds=[0.5, 0.7, 0.75])
        metric = MeanAveragePrecision(box_format="cxcywh", iou_thresholds=[0.5])

        self.set_eval()  # Set the model to evaluation mode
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
                
                # Prepare ground truths for evaluation with non-zero filtering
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
                            "boxes": valid_boxes[:, 1:5],  # Extract bounding boxes
                            "labels": valid_boxes[:, 0].to(torch.int64)  # Extract labels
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