import numpy as np
import cv2
from PIL import Image
import os

def fuse_maps(maps_dict, weights=None):
    """
    Takes dictionary of 2D arrays {'ela': map1, 'noise': map2, ...}
    and applies a weighted average rule.
    """
    if weights is None:
        weights = {k: 1.0 / len(maps_dict) for k in maps_dict}
        
    shape = next(iter(maps_dict.values())).shape
    final_map = np.zeros(shape, dtype=np.float32)
    
    for key, map_data in maps_dict.items():
        w = weights.get(key, 0.0)
        final_map += w * map_data
        
    return np.clip(final_map, 0.0, 1.0)


def post_process_mask(pred_binary):
    """Cleans up isolated noise speckles and smooths region boundaries"""
    kernel = np.ones((7, 7), np.uint8)
    opened = cv2.morphologyEx(pred_binary, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    
    return cleaned


# def compute_metrics(pred_mask, gt_mask, threshold=0.5):
#     """Computes binary classification metrics against ground truth"""
#     pred_binary = (pred_mask >= threshold).astype(np.uint8)
#     gt_binary = (gt_mask > 0).astype(np.uint8)
    
#     intersection = np.logical_and(pred_binary, gt_binary).sum()
#     union = np.logical_or(pred_binary, gt_binary).sum()
    
#     true_positive = intersection
#     false_positive = pred_binary.sum() - intersection
#     false_negative = gt_binary.sum() - intersection
    
#     precision = true_positive / (true_positive + false_positive + 1e-7)
#     recall = true_positive / (true_positive + false_negative + 1e-7)
#     f1 = 2 * (precision * recall) / (precision + recall + 1e-7)
#     iou = intersection / (union + 1e-7)
    
#     return {"Precision": precision, "Recall": recall, "F1-Score": f1, "IoU": iou}

def compute_metrics_otsu(pred_mask, gt_mask, apply_post=False):
    """Computes binary metrics using Otsu's adaptive thresholding on the suspicion map"""
    # Scale pred_map to 0-255 uint8 for OpenCV
    pred_uint8 = (pred_mask * 255).astype(np.uint8)
    
    # Automatically find optimal threshold using Otsu's method
    _, pred_binary = cv2.threshold(pred_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if apply_post:
        pred_binary = post_process_mask(pred_binary)

    pred_binary = (pred_binary > 0).astype(np.uint8)
    gt_binary = (gt_mask > 0).astype(np.uint8)
    
    intersection = np.logical_and(pred_binary, gt_binary).sum()
    union = np.logical_or(pred_binary, gt_binary).sum()
    
    true_positive = intersection
    false_positive = pred_binary.sum() - intersection
    false_negative = gt_binary.sum() - intersection
    
    precision = true_positive / (true_positive + false_positive + 1e-7)
    recall = true_positive / (true_positive + false_negative + 1e-7)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-7)
    iou = intersection / (union + 1e-7)
    
    return {"Precision": precision, "Recall": recall, "F1-Score": f1, "IoU": iou}



class RobustnessTester:
    def __init__(self, image_path):
        self.image_path = image_path
        self.original_image = cv2.imread(image_path)
        self.pil_image = Image.open(image_path).convert('RGB')

    def apply_gaussian_blur(self, kernel_size=5):
        """Applies Gaussian blur with a given odd kernel size"""
        if kernel_size % 2 == 0:
            kernel_size += 1
        return cv2.GaussianBlur(self.original_image, (kernel_size, kernel_size), 0)

    def apply_scaling(self, scale_factor=0.8):
        """Downscales image by scale_factor and upscales back to original dimensions"""
        h, w = self.original_image.shape[:2]
        new_w, new_h = int(w * scale_factor), int(h * scale_factor)
        
        # Downscale
        down = cv2.resize(self.original_image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        # Upscale back to match original grid dimensions for mask evaluation
        upscaled = cv2.resize(down, (w, h), interpolation=cv2.INTER_LINEAR)
        return upscaled

    def generate_test_suite(self):
        """Streamlined test suite focusing on key noise-suppression conditions"""
        # Other actions experimented with are - JPEG recompression & apply additive_noise
        test_suite = {
            "clean": self.original_image,
            "blur_5": self.apply_gaussian_blur(5),
            "scale_0.5": self.apply_scaling(0.5)
        }
        return test_suite