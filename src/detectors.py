import cv2
import numpy as np
from PIL import Image, ImageChops, ImageEnhance

class Forensics:
    def __init__(self, image_path):
        self.image_path = image_path
        self.img_bgr = cv2.imread(image_path)
        self.img_pil = Image.open(image_path).convert('RGB')
        self.gray = cv2.cvtColor(self.img_bgr, cv2.COLOR_BGR2GRAY)

    def run_ela(self, quality=90):
        """Error Level Analysis (Krawetz, 2007) - Returns normalized [0, 1] map"""
        temp_path = "temp_resaved.jpg"
        self.img_pil.save(temp_path, 'JPEG', quality=quality)
        resaved_pil = Image.open(temp_path)
        
        ela_img = ImageChops.difference(self.img_pil, resaved_pil)
        extrema = ela_img.getextrema()
        max_diff = max([ex[1] for ex in extrema]) if extrema else 1
        scale_factor = 255.0 / max_diff if max_diff > 0 else 1
        
        enhancer = ImageEnhance.Brightness(ela_img)
        ela_enhanced = enhancer.enhance(scale_factor)
        
        # Convert to grayscale numpy float array normalized to [0.0, 1.0]
        ela_gray = cv2.cvtColor(np.array(ela_enhanced), cv2.COLOR_RGB2GRAY)
        return ela_gray.astype(np.float32) / 255.0

    def run_noise_variance(self, block_size=64):
        """Noise Inconsistency Analysis (Mahdian & Saic, 2009)"""
        gray_f = self.gray.astype(np.float32)
        blurred = cv2.GaussianBlur(gray_f, (5, 5), 0)
        noise_residual = gray_f - blurred
        
        h, w = noise_residual.shape
        variance_map = np.zeros((h, w), dtype=np.float32)
        
        for y in range(0, h - block_size + 1, block_size):
            for x in range(0, w - block_size + 1, block_size):
                block = noise_residual[y:y+block_size, x:x+block_size]
                var = np.var(block)
                variance_map[y:y+block_size, x:x+block_size] = var
                
        # Normalize to [0.0, 1.0]
        norm_var = cv2.normalize(variance_map, None, 0.0, 1.0, cv2.NORM_MINMAX)
        return norm_var

    def run_gradient_analysis(self):
        """Gradient & Edge Boundary Analysis (Mahdian & Saic, 2007)"""
        sobel_x = cv2.Sobel(self.gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(self.gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        
        norm_grad = cv2.normalize(gradient_magnitude, None, 0.0, 1.0, cv2.NORM_MINMAX)
        return norm_grad.astype(np.float32)

    def detect_block_based(self, block_size=8, shift_thresh=20):
        """Block-Based Detection (Fridrich et al., 2003)"""
        h, w = self.gray.shape
        features, coordinates = [], []

        for y in range(0, h - block_size + 1, 4):  # Step by 4 for efficiency
            for x in range(0, w - block_size + 1, 4):
                block = self.gray[y:y+block_size, x:x+block_size].astype(np.float32)
                dct = cv2.dct(block)
                reduced_dct = dct[:4, :4].flatten()
                features.append(reduced_dct)
                coordinates.append((x, y))

        if not features:
            return np.zeros((h, w), dtype=np.float32)

        features = np.array(features)
        sorted_indices = np.lexsort(features.T)
        match_map = np.zeros((h, w), dtype=np.float32)

        for i in range(len(sorted_indices) - 1):
            idx1, idx2 = sorted_indices[i], sorted_indices[i+1]
            if np.allclose(features[idx1], features[idx2], atol=1.5):
                pos1, pos2 = coordinates[idx1], coordinates[idx2]
                if np.hypot(pos1[0] - pos2[0], pos1[1] - pos2[1]) > shift_thresh:
                    cv2.rectangle(match_map, pos1, (pos1[0]+block_size, pos1[1]+block_size), 1.0, -1)
                    cv2.rectangle(match_map, pos2, (pos2[0]+block_size, pos2[1]+block_size), 1.0, -1)

        return np.clip(match_map, 0.0, 1.0)

    def detect_keypoint_sift(self):
        """Keypoint-Based Detection (Amerini et al., 2011)"""
        h, w = self.gray.shape
        match_map = np.zeros((h, w), dtype=np.float32)
        
        sift = cv2.SIFT_create()
        keypoints, descriptors = sift.detectAndCompute(self.gray, None)

        if descriptors is None or len(keypoints) < 2:
            return match_map

        bf = cv2.BFMatcher()
        matches = bf.knnMatch(descriptors, descriptors, k=2)

        for m, n in matches:
            if m.distance < 0.75 * n.distance:
                pt1 = tuple(map(int, keypoints[m.queryIdx].pt))
                pt2 = tuple(map(int, keypoints[m.trainIdx].pt))
                if np.hypot(pt1[0]-pt2[0], pt1[1]-pt2[1]) > 15:
                    cv2.line(match_map, pt1, pt2, 1.0, thickness=3)

        # Apply slight blur/dilation to spread keypoint lines into a localized region mask
        match_map = cv2.dilate(match_map, np.ones((15, 15), np.uint8))
        return np.clip(match_map, 0.0, 1.0)