import cv2
import matplotlib.pyplot as plt
import os
import numpy as np
from glob import glob
import random

import detectors
import evaluation


# class CasiatDatasetLoader:
#     def __init__(self, base_dir="../data/CASIA2"):
#         self.base_dir = base_dir
#         self.tp_dir = os.path.join(base_dir, "Tp")
#         self.gt_dir = os.path.join(base_dir, "Gt")
#         self.au_dir = os.path.join(base_dir, "Au")

#     def get_tampered_samples(self, limit=None):
#         """
#         Returns a list of tuples: (image_path, ground_truth_mask_path)
#         for tampered images that have an available ground-truth mask.
#         """
#         tp_images = sorted(glob(os.path.join(self.tp_dir, "*.*")))
#         samples = []

#         for img_path in tp_images:
#             filename = os.path.basename(img_path)
#             # Assuming mask filename matches image filename or has a standard suffix (e.g., _gt.png)
#             base_name, _ = os.path.splitext(filename)
            
#             # Look for matching ground truth mask
#             possible_mask_names = [
#                 os.path.join(self.gt_dir, f"{base_name}_gt.png"),
#                 os.path.join(self.gt_dir, f"{base_name}.png"),
#                 os.path.join(self.gt_dir, filename)
#             ]
            
#             mask_path = next((p for p in possible_mask_names if os.path.exists(p)), None)
            
#             if mask_path:
#                 samples.append((img_path, mask_path))
                
#         if limit:
#             samples = samples[:limit]
            
#         return samples

#     def load_sample_pair(self, img_path, mask_path):
#         """Loads image and its ground truth mask as binary numpy arrays"""
#         image = cv2.imread(img_path)
#         # Ground truth masks are typically loaded in grayscale
#         mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
#         # Resize mask if dimensions mismatch due to dataset formatting quirks
#         if image.shape[:2] != mask.shape[:2]:
#             mask = cv2.resize(mask, (image.shape[1], image.shape[0]))
            
#         return image, mask


class DatasetLoader:
    def __init__(self, base_dir="../data/casia2"):
        self.base_dir = base_dir
        self.tp_dir = os.path.join(base_dir, "Tp")
        self.gt_dir = os.path.join(base_dir, "Gt")
        self.au_dir = os.path.join(base_dir, "Au")

    def get_tampered_samples(self, limit=None):
        """
        Recursively finds tampered images and matches them with their corresponding ground-truth masks,
        handling naming differences in CASIA v2.0.
        """
        tp_images = sorted(glob(os.path.join(self.tp_dir, "**", "*.*"), recursive=True))
        
        # Build a lookup dictionary of available ground-truth masks by their base filename
        # e.g., {"Tp_S_n_the00078_pla00001_10186": "path/to/mask.png"}
        gt_masks_dict = {}
        gt_paths = glob(os.path.join(self.gt_dir, "**", "*.*"), recursive=True)
        for gt_path in gt_paths:
            gt_filename = os.path.basename(gt_path)
            gt_basename, _ = os.path.splitext(gt_filename)
            clean_name = gt_basename.replace("_gt", "").replace("_mask", "")
            gt_masks_dict[clean_name] = gt_path

        samples = []
        for img_path in tp_images:
            filename = os.path.basename(img_path)
            base_name, _ = os.path.splitext(filename)

            matched_gt_path = None
            if base_name in gt_masks_dict:
                matched_gt_path = gt_masks_dict[base_name]
            else:
                for clean_key, path in gt_masks_dict.items():
                    if base_name in clean_key or clean_key in base_name:
                        matched_gt_path = path
                        break
            
            if matched_gt_path and os.path.exists(matched_gt_path):
                samples.append((img_path, matched_gt_path))

        print(f"Successfully matched {len(samples)} tampered images with ground-truth masks out of {len(tp_images)} total.")
        
        if limit:
            # samples = samples[:limit]
            samples = random.sample(samples, limit)
            
        return samples

    def load_sample_pair(self, img_path, mask_path):
        """Loads image and its ground truth mask as binary numpy arrays"""
        image = cv2.imread(img_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
        # Resize mask if dimensions mismatch due to dataset formatting quirks
        if image.shape[:2] != mask.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]))
            
        # Ensure mask is binary (0 or 255)
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
            
        return image, mask

class ForensicPipeline:
    def __init__(self, image_path=None, weights=None, apply_post=False):
        self.image_path = image_path
        self.weights = weights
        self.apply_post = apply_post

    def process_single_image(self):
        if not self.image_path:
            raise ValueError("No image path provided for single-image mode.")
            
        print(f"Running forensic pipeline on: {self.image_path}")
        f = detectors.Forensics(self.image_path)
        maps = {
            'ela': f.run_ela(),
            'noise': f.run_noise_variance(),
            'gradient': f.run_gradient_analysis(),
            'copy_move_block': f.detect_block_based(),
            'copy_move_sift': f.detect_keypoint_sift()
        }
        final_overlay = evaluation.fuse_maps(maps, weights=self.weights)
        self._plot_results(f.img_bgr, maps, final_overlay)

        return final_overlay

    def run_batch_evaluation(self, limit=10):
        loader = DatasetLoader()
        samples = loader.get_tampered_samples(limit=limit)
        print(f"Found {len(samples)} valid evaluation samples with ground-truth masks.")

        total_metrics = {"Precision": 0, "Recall": 0, "F1-Score": 0, "IoU": 0}
        for idx, (img_path, mask_path) in enumerate(samples):
            print(f"Processing [{idx+1}/{len(samples)}]: {os.path.basename(img_path)}")
            img, gt_mask = loader.load_sample_pair(img_path, mask_path)
            f = detectors.Forensics(img_path)
            maps = {
                'ela': f.run_ela(),
                'noise': f.run_noise_variance(),
                'gradient': f.run_gradient_analysis(),
                'copy_move_block': f.detect_block_based(),
                'copy_move_sift': f.detect_keypoint_sift()
            }

            # Maybe try GRADIENT DESCENT here
            custom_weights = {
                'ela': 0.25,
                'noise': 0.15,
                'gradient': 0.20,
                'copy_move_block': 0.20,
                'copy_move_sift': 0.20
            }
            pred_map = evaluation.fuse_maps(maps, weights=custom_weights)

            # metrics = evaluation.compute_metrics(pred_map, gt_mask, threshold=0.5)
            metrics = evaluation.compute_metrics_otsu(pred_map, gt_mask, apply_post=self.apply_post)

            for k in total_metrics:
                total_metrics[k] += metrics[k]

        print("\n--- Batch Evaluation Results ---")
        for k in total_metrics:
            avg_val = total_metrics[k] / len(samples) if samples else 0
            print(f"Average {k}: {avg_val:.4f}")

    def _plot_results(self, original_bgr, maps, final_overlay):
        plt.figure(figsize=(15, 10))
        
        plt.subplot(2, 3, 1)
        plt.title("Original Image")
        plt.imshow(cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        
        plot_items = [
            ("ELA Map", maps['ela'], 'gray'),
            ("Noise Inconsistency", maps['noise'], 'jet'),
            ("Gradient Map", maps['gradient'], 'gray'),
            ("Copy-Move (SIFT)", maps['copy_move_sift'], 'gray'),
            ("Final Fused Overlay", final_overlay, 'hot')
        ]
        
        for idx, (title, img_map, cmap) in enumerate(plot_items, start=2):
            plt.subplot(2, 3, idx)
            plt.title(title)
            plt.imshow(img_map, cmap=cmap)
            plt.axis('off')
            
        plt.tight_layout()
        plt.show()
