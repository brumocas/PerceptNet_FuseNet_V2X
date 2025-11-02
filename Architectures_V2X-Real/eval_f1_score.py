# -*- coding: utf-8 -*-
# Author: Bruno Costa <up202004966@fe.up.pt>

import torch
import random
import numpy as np
import os
import argparse 


from tqdm import tqdm
from ObjectDetection import ObjectDetectionClass 


class ObjectDetectionEvaluator(ObjectDetectionClass):
    """
    ObjectDetectionEvaluator for multiple datasets and multiple detection models
    """
    def __init__(self, yaml_file_path, weights_path=None):
        super(ObjectDetectionEvaluator, self).__init__(yaml_file_path, weights_path=weights_path)  # Call parent's __init__ method
        # Override evaluation seed for stability
        self.seed = 0 
        self.set_seed()

        # Create the dictionary for evaluation.
        self.result_stat = { 0.3: {'tp': [], 'fp': [], 'gt': 0, 'score': []},                
                            0.5: {'tp': [], 'fp': [], 'gt': 0, 'score': []}}
    

    @staticmethod
    def compute_iou(det_box, gt_box_list):
        """
        Compute the Intersection over Union (IoU) between a detection box and a list of ground truth boxes.
        
        Parameters
        ----------
        det_box : numpy.ndarray
            The detection box in format [class_id, xc, yc, h, w] (center x, center y, height, width).
        gt_box_list : list
            List of ground truth boxes, each in format [class_id, xc, yc, h, w].
            
        Returns
        -------
        numpy.ndarray
            Array of IoU values between the detection and each ground truth box.
        """
        
        # Number of ground truth boxes
        n_gt = len(gt_box_list)
        ious = np.zeros(n_gt)
        
        # Convert detection box from [xc, yc, h, w] to [x_min, y_min, x_max, y_max]
        det_class_id, det_xc, det_yc, det_h, det_w = det_box
        det_x1 = det_xc - det_w/2
        det_y1 = det_yc - det_h/2
        det_x2 = det_xc + det_w/2
        det_y2 = det_yc + det_h/2
        det_area = det_h * det_w
        
        for i, gt_box in enumerate(gt_box_list):
            # Convert ground truth box from [xc, yc, h, w] to [x_min, y_min, x_max, y_max]
            gt_class_id, gt_xc, gt_yc, gt_h, gt_w = gt_box
            gt_x1 = gt_xc - gt_w/2
            gt_y1 = gt_yc - gt_h/2
            gt_x2 = gt_xc + gt_w/2
            gt_y2 = gt_yc + gt_h/2
            gt_area = gt_h * gt_w
            
            # Calculate intersection coordinates
            x1 = max(det_x1, gt_x1)
            y1 = max(det_y1, gt_y1)
            x2 = min(det_x2, gt_x2)
            y2 = min(det_y2, gt_y2)
            
            # Calculate intersection area
            width = max(0, x2 - x1)
            height = max(0, y2 - y1)
            intersection_area = width * height
            
            # Calculate union area
            union_area = det_area + gt_area - intersection_area
            
            # Calculate IoU
            if union_area > 0 and det_class_id == gt_class_id:
                ious[i] = intersection_area / union_area
        
        return ious


    @staticmethod
    def torch_tensor_to_numpy(torch_tensor):
        """
        Convert a torch tensor to numpy.

        Parameters
        ----------
        torch_tensor : torch.Tensor

        Returns
        -------
        A numpy array.
        """
        return torch_tensor.numpy() if not torch_tensor.is_cuda else \
            torch_tensor.cpu().detach().numpy()
    

    def calculate_tp_fp(self, det_boxes, det_score, det_classes, gt_boxes, result_stat, iou_thresh=0.5):
        """
        Calculate the true positive and false positive numbers of the current
        frames.

        Parameters
        ----------
        det_boxes : torch.Tensor
            The detection bounding box (N, 4).
        det_score :torch.Tensor
            The confidence score for each preditect bounding box.
        det_class : torch.Tensor
            The class of each predicted bounding box.
        gt_boxes : torch.Tensor
            The groundtruth bounding box.
        result_stat: dict
            A dictionary contains fp, tp and gt number.
        iou_thresh : float
            The iou thresh.
        """

        # fp, tp and gt in the current frame
        fp = []
        tp = []
        gt = gt_boxes.shape[0]
        if det_boxes is not None:

            # convert bounding boxes to numpy array
            #det_score = det_score.squeeze(-1)

            # convert bounding boxes to numpy array
            det_boxes = self.torch_tensor_to_numpy(det_boxes)
            det_score = self.torch_tensor_to_numpy(det_score)
            det_classes = self.torch_tensor_to_numpy(det_classes)
            gt_boxes = self.torch_tensor_to_numpy(gt_boxes)

            # Concat the class and bounding box
            det_boxes = np.concatenate((det_classes[:, np.newaxis], det_boxes), axis=1) # (N, 5)

            # sort the prediction bounding box by score
            score_order_descend = np.argsort(-det_score)
            det_score = det_score[score_order_descend] # from high to low
            det_classes = det_classes[score_order_descend] # from high to low
            det_list = det_boxes
            gt_list = list(gt_boxes)

            
            # match prediction and gt bounding box
            for i in range(score_order_descend.shape[0]):
                # Get the detection bounding box
                det = det_list[score_order_descend[i]]

                # Compute IoU between detection and ground truth
                ious = self.compute_iou(det, gt_list)

                # If no ground truth or IoU is below threshold, it's a false positive
                # If IoU is above threshold, it's a true positive
                if len(gt_list) == 0 or np.max(ious) < iou_thresh:
                    fp.append(1)
                    tp.append(0)
                    continue
                    
                # If IoU is above threshold, it's a true positive and the class is the same
                # Append the true positive and false positive counts
                fp.append(0)
                tp.append(1)

                gt_index = np.argmax(ious)
                gt_list.pop(gt_index)

            result_stat[iou_thresh]['score'] += det_score.tolist()

        result_stat[iou_thresh]['fp'] += fp
        result_stat[iou_thresh]['tp'] += tp
        result_stat[iou_thresh]['gt'] += gt
    

    @staticmethod
    def f1_score(tp, fp, gt):
        """
        Calculate the F1-Score.

        Parameters
        ----------
        tp : torch.Tensor
            True positive.
        fp : torch.Tensor
            False positive.
        gt : torch.Tensor
            Ground truth.

        Returns
        -------
        float
            The F1-Score.
        """
        
        tp = tp.sum()
        fp = fp.sum()
        gt = gt.sum()

        # Calculate precision and recall
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / gt if gt > 0 else 0

        # Calculate F1-Score
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        return precision, recall, f1_score
    

    def evaluate_dataloader(self, dataloader):
        """
        Evaluate the object detection model using F1-Score metric.
        
        Args:
            dataloader (DataLoader): DataLoader containing images and ground truth annotations.
            
        Returns:
            dict: Evaluation metrics (F1-Score).
        """

        self.model.set_eval()  # Set the model to evaluation mode
        self.model.predict = True
        num_samples = 0
        
        with torch.no_grad():  # Disable gradient computation
            for batch in tqdm(dataloader, desc="Evaluating"):  # Add progress bar
                #print("Loaded data...")
                inputs, labels = list(batch['ego'].values())[:2]

                # Move inputs and ground truths to the device
                inputs = inputs.to(self.device).float()
                gts = labels.to(self.device).float()
                gts = gts.squeeze()     # Shape: (N, 5)

                """
                try:
                    gts = gts[:, 1:]       # Shape: (N, 4)
                except IndexError:
                    continue
                """

                # Forward pass
                bboxes, scores = self.model(inputs)

                # Ensure scores are tensor of type float
                scores = scores.float()
                
                # Get the highest score and corresponding class for each box
                max_scores, predicted_classes = torch.max(scores, dim=-1)
                
                # Filter predictions based on threshold
                mask = max_scores > self.threshold
                
                filtered_bboxes, filtered_scores, filtered_classes = [], [], []
                for i in range(bboxes.shape[0]):  # Loop over batch
                    filtered_bboxes.append(bboxes[i][mask[i]])
                    filtered_scores.append(max_scores[i][mask[i]])
                    filtered_classes.append(predicted_classes[i][mask[i]])


                # Update metrics
                # NOTE: Only works for batch size of 1
                self.calculate_tp_fp(
                    det_boxes=filtered_bboxes[0], 
                    det_score=filtered_scores[0], 
                    det_classes=filtered_classes[0],
                    gt_boxes=gts, 
                    result_stat=self.result_stat,
                    iou_thresh=0.3
                    )
                
                self.calculate_tp_fp(
                    det_boxes=filtered_bboxes[0], 
                    det_score=filtered_scores[0], 
                    det_classes=filtered_classes[0],
                    gt_boxes=gts, 
                    result_stat=self.result_stat,
                    iou_thresh=0.5
                    )
                
                # Number of samples in the batch
                num_samples += len(inputs)
        
        # Convert lists to numpy arrays
        self.result_stat[0.3]['tp'] = torch.tensor(self.result_stat[0.3]['tp'])
        self.result_stat[0.3]['fp'] = torch.tensor(self.result_stat[0.3]['fp'])
        self.result_stat[0.3]['gt'] = torch.tensor(self.result_stat[0.3]['gt'])
        self.result_stat[0.5]['tp'] = torch.tensor(self.result_stat[0.5]['tp'])
        self.result_stat[0.5]['fp'] = torch.tensor(self.result_stat[0.5]['fp'])
        self.result_stat[0.5]['gt'] = torch.tensor(self.result_stat[0.5]['gt'])

        # Compute F1-Score for 0.3 threshold
        precision_30, recall_30, f1_score_30 = self.f1_score(tp=self.result_stat[0.3]['tp'],
                                    fp=self.result_stat[0.3]['fp'],
                                    gt=self.result_stat[0.3]['gt'])
        
        # Compute F1-Score for 0.5 threshold
        precision_50, recall_50, f1_score_50 = self.f1_score(tp=self.result_stat[0.5]['tp'],
                                    fp=self.result_stat[0.5]['fp'],
                                    gt=self.result_stat[0.5]['gt'])
        
        # Return evaluation results
        return {
            "num_samples": num_samples,
            "precision@0.3": precision_30,
            "recall@0.3": recall_30,
            "f1_score@0.3": f1_score_30,
            "precision@0.5": precision_50,
            "recall@0.5": recall_50,
            "f1_score@0.5": f1_score_50,
        }
    
    
    def evaluate_all(self):
        """Evaluate train, validation, and test datasets."""
        train_results = None
        valid_results = None
        test_results = None

        #print("Evaluating Train Data:")
        #train_results = self.evaluate_dataloader(self.train_dl)
        #print(f"Threshold: {self.threshold}")
        #print(f"Train Results: {train_results}")

        #print("Evaluating Validation Data:")
        #valid_results = self.evaluate_dataloader(self.valid_dl)
        #print(f"Threshold: {self.threshold}")
        #print(f"Validation Results: {valid_results}")

        print("Evaluating Test Data:")
        test_results = self.evaluate_dataloader(self.test_dl)
        print(f"Threshold: {self.threshold}")
        print(f"Test Results: {test_results}")


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Object Detection Model F1-Score Evaluator")
    parser.add_argument(
        "--config", 
        required=True, 
        help="Path to the YAML configuration file (e.g., '/Architectures/hypes_yaml/tpv_single_agent.yaml')"
    )
    parser.add_argument(
        "--weights", 
        required=True, 
        help="Path to the model weights file (e.g., 'Architectures/runs_server/tpv_train_cart_best.pth')"
    )
    return parser.parse_args()


if __name__ == '__main__':
    # Parse command-line arguments
    args = parse_args()

    # Initialize evaluator with YAML configuration and threshold
    evaluator = ObjectDetectionEvaluator(yaml_file_path=args.config, weights_path=args.weights)

    # Evaluate the model on train, validation, and test datasets
    evaluator.evaluate_all()