# -*- coding: utf-8 -*-
# Author: Runsheng Xu <rxx3386@ucla.edu>, Yifan Lu <yifan_lu@sjtu.edu.cn>
# License: TDG-Attribution-NonCommercial-NoDistrib

# NOTE: Used only for opencood evaluation
import os

import numpy as np
import torch

from utils import common_utils
from hypes_yaml import yaml_utils

def compute_iou(det_box, gt_box_list):
    """
    Compute the Intersection over Union (IoU) between a detection box and a list of ground truth boxes.
    
    Parameters
    ----------
    det_box : numpy.ndarray
        The detection box in format [xc, yc, h, w] (center x, center y, height, width).
    gt_box_list : list
        List of ground truth boxes, each in format [xc, yc, h, w].
        
    Returns
    -------
    numpy.ndarray
        Array of IoU values between the detection and each ground truth box.
    """
    
    # Number of ground truth boxes
    n_gt = len(gt_box_list)
    ious = np.zeros(n_gt)
    
    # Convert detection box from [xc, yc, h, w] to [x_min, y_min, x_max, y_max]
    det_xc, det_yc, det_h, det_w = det_box
    det_x1 = det_xc - det_w/2
    det_y1 = det_yc - det_h/2
    det_x2 = det_xc + det_w/2
    det_y2 = det_yc + det_h/2
    det_area = det_h * det_w
     
    for i, gt_box in enumerate(gt_box_list):
        # Convert ground truth box from [xc, yc, h, w] to [x_min, y_min, x_max, y_max]
        gt_xc, gt_yc, gt_h, gt_w = gt_box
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
        if union_area > 0:
            ious[i] = intersection_area / union_area
    
    return ious


def voc_ap(rec, prec):
    """
    VOC 2010 Average Precision.
    """
    rec.insert(0, 0.0)
    rec.append(1.0)
    mrec = rec[:]

    prec.insert(0, 0.0)
    prec.append(0.0)
    mpre = prec[:]

    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    i_list = []
    for i in range(1, len(mrec)):
        if mrec[i] != mrec[i - 1]:
            i_list.append(i)

    ap = 0.0
    for i in i_list:
        ap += ((mrec[i] - mrec[i - 1]) * mpre[i])
    return ap, mrec, mpre


def calculate_tp_fp(det_boxes, det_score, gt_boxes, result_stat, iou_thresh):
    """
    Calculate the true positive and false positive numbers of the current
    frames.

    Parameters
    ----------
    det_boxes : torch.Tensor
        The detection bounding box (N, 4).
    det_score :torch.Tensor
        The confidence score for each preditect bounding box.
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
        det_boxes = common_utils.torch_tensor_to_numpy(det_boxes)
        det_score = common_utils.torch_tensor_to_numpy(det_score)
        gt_boxes = common_utils.torch_tensor_to_numpy(gt_boxes)

        # sort the prediction bounding box by score
        score_order_descend = np.argsort(-det_score)
        det_score = det_score[score_order_descend] # from high to low
        det_list = det_boxes
        gt_list = list(gt_boxes)

        
        # match prediction and gt bounding box
        for i in range(score_order_descend.shape[0]):
            det = det_list[score_order_descend[i]]
            ious = compute_iou(det, gt_list)
            if len(gt_list) == 0 or np.max(ious) < iou_thresh:
                fp.append(1)
                tp.append(0)
                continue

            fp.append(0)
            tp.append(1)

            gt_index = np.argmax(ious)
            gt_list.pop(gt_index)

        result_stat[iou_thresh]['score'] += det_score.tolist()

    result_stat[iou_thresh]['fp'] += fp
    result_stat[iou_thresh]['tp'] += tp
    result_stat[iou_thresh]['gt'] += gt


def calculate_ap(result_stat, iou, global_sort_detections):
    """
    Calculate the average precision and recall, and save them into a txt.

    Parameters
    ----------
    result_stat : dict
        A dictionary contains fp, tp and gt number.
        
    iou : float
        The threshold of iou.

    global_sort_detections : bool
        Whether to sort the detection results globally.
    """
    iou_5 = result_stat[iou]

    if global_sort_detections:
        fp = np.array(iou_5['fp'])
        tp = np.array(iou_5['tp'])
        score = np.array(iou_5['score'])

        assert len(fp) == len(tp) and len(tp) == len(score)
        sorted_index = np.argsort(-score)
        fp = fp[sorted_index].tolist()
        tp = tp[sorted_index].tolist()
        
    else:
        fp = iou_5['fp']
        tp = iou_5['tp']
        assert len(fp) == len(tp)

    gt_total = iou_5['gt']

    cumsum = 0
    for idx, val in enumerate(fp):
        fp[idx] += cumsum
        cumsum += val

    cumsum = 0
    for idx, val in enumerate(tp):
        tp[idx] += cumsum
        cumsum += val

    rec = tp[:]
    for idx, val in enumerate(tp):
        rec[idx] = float(tp[idx]) / gt_total

    prec = tp[:]
    for idx, val in enumerate(tp):
        prec[idx] = float(tp[idx]) / (fp[idx] + tp[idx])

    ap, mrec, mprec = voc_ap(rec[:], prec[:])

    return ap, mrec, mprec


def eval_final_results(result_stat, global_sort_detections):
    dump_dict = {}

    ap_50, mrec_50, mpre_50 = calculate_ap(result_stat, 0.50, global_sort_detections)
    ap_70, mrec_70, mpre_70 = calculate_ap(result_stat, 0.70, global_sort_detections)

    dump_dict.update({'ap_50': ap_50,
                      'ap_70': ap_70,
                      'mpre_50': mpre_50,
                      'mrec_50': mrec_50,
                      'mpre_70': mpre_70,
                      'mrec_70': mrec_70,
                      })
    
    print('The Average Precision at IOU 0.5 is %.2f'
          '\nThe Average Precision at IOU 0.7 is %.2f' % (ap_50*100, ap_70*100))