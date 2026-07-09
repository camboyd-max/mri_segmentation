import numpy as np
from torch.utils.data import Dataset
from pathlib import Path
import random
import torch
from monai.transforms import (RandFlipd, RandRotated, RandZoomd, RandGaussianNoised, RandAdjustContrastd, 
                              Rand2DElasticd, RandScaleIntensityd, RandShiftIntensityd, Compose)

class ImageDataset(Dataset):
    """
    Dataset for medical image segmentation with patch extraction.
    
    Updated Features (7/7/26):
    1. Sliding window inference (for full image segmentation)
    2. Multiple patches per slice (for training data augmentation)
    3. Comprehensive augmentations (for model robustness)
    """
    
    def __init__(self, data_dir, patch_size=(128, 128), foreground_prob=0.67, 
                 split='train', augment=True, patches_per_slice=1):
        """
        Args:
            data_dir: Path to preprocessed data
            patch_size: (height, width) for patches
            foreground_prob: Probability of forcing foreground in patch
            split: 'train', 'val', or 'test'
            augment: Whether to apply augmentation
            patches_per_slice: Number of patches to extract per slice (FEATURE 2)
        """
        self.data_dir = Path(data_dir)
        self.patch_size = patch_size
        self.foreground_prob = foreground_prob
        self.split = split
        self.patches_per_slice = patches_per_slice
        
        # Find cases
        images_dir = self.data_dir / "images"
        labels_dir = self.data_dir / "labels"
        
        self.case_ids = sorted([f.name.replace(".npy", "") for f in images_dir.glob("*.npy")])
        
        if not self.case_ids:
            raise ValueError(f"No cases found in {images_dir}")
        
        # Build index mapping with patches_per_slice entries per slice (FEATURE 2)
        self.sample_indices = []
        self.slice_counts = {}  # Store for sliding window
        
        for case_id in self.case_ids:
            label_path = labels_dir / f"{case_id}.npy"
            label_data = np.load(label_path)
            num_slices = label_data.shape[2] if label_data.ndim == 3 else 1
            self.slice_counts[case_id] = num_slices
            
            for slice_idx in range(num_slices):
                for _ in range(patches_per_slice):
                    self.sample_indices.append((case_id, slice_idx))
        
        self.total_samples = len(self.sample_indices)
        print(f"[{split}] Loaded {len(self.case_ids)} cases, {self.total_samples} patches ")
        
        # Augmentation pipeline 
        if augment and split == 'train':
            self.transform = Compose([
                # Spatial augmentations
                RandFlipd(keys=['image', 'label'], spatial_axis=[0, 1], prob=0.5),
                RandRotated(keys=['image', 'label'], range_x=np.pi/2, prob=0.3),
                RandZoomd(keys=['image', 'label'], min_zoom=0.8, max_zoom=1.2, prob=0.2),
                Rand2DElasticd( 
                    keys=['image', 'label'],
                    spacing=(30, 30),  # Controls the smoothness of the deformation
                    magnitude_range=(5, 6),  # Controls the amplitude
                    prob=0.2,
                    rotate_range=(np.pi/4,),
                    scale_range=(0.2, 0.2),
                    translate_range=(100, 100),
                    padding_mode='zeros'
                ),
                # Intensity augmentations (image only)
                RandGaussianNoised(keys=['image'], prob=0.3),
                RandAdjustContrastd(keys=['image'], prob=0.3),
                RandScaleIntensityd(keys=['image'], factors=0.2, prob=0.2),
                RandShiftIntensityd(keys=['image'], offsets=0.1, prob=0.2),
            ])
        else:
            self.transform = None
        
        self.images_dir = images_dir
        self.labels_dir = labels_dir
    
    def __len__(self):
        return self.total_samples
    
    def __getitem__(self, idx):
        """Extract a single random patch from a slice."""
        case_id, slice_idx = self.sample_indices[idx]
        
        image_path = self.images_dir / f"{case_id}.npy"
        label_path = self.labels_dir / f"{case_id}.npy"
        
        image = np.load(image_path)
        label = np.load(label_path)
        
        # Extract slice
        if len(image.shape) == 3:
            image_slice = image[:, :, slice_idx]
            label_slice = label[:, :, slice_idx]
        else:
            image_slice = image
            label_slice = label
        
        h, w = image_slice.shape
        patch_h, patch_w = self.patch_size
        
        # Foreground sampling
        extract_foreground = random.random() < self.foreground_prob
        
        if extract_foreground:
            fg_pixels = np.where(label_slice > 0)
            if len(fg_pixels[0]) > 0:
                rand_idx = random.randint(0, len(fg_pixels[0]) - 1)
                fg_y, fg_x = fg_pixels[0][rand_idx], fg_pixels[1][rand_idx]
                y = max(0, min(fg_y - patch_h//2, h - patch_h))
                x = max(0, min(fg_x - patch_w//2, w - patch_w))
            else:
                y = random.randint(0, h - patch_h)
                x = random.randint(0, w - patch_w)
        else:
            y = random.randint(0, h - patch_h)
            x = random.randint(0, w - patch_w)
        
        # Extract patch
        image_patch = image_slice[y:y+patch_h, x:x+patch_w]
        label_patch = label_slice[y:y+patch_h, x:x+patch_w]
        
        # Add channel dimension for MONAI
        image_patch = image_patch[np.newaxis, :, :]  # (1, H, W)
        label_patch = label_patch[np.newaxis, :, :]  # (1, H, W)
        
        # Apply transforms
        if self.transform:
            data = {'image': image_patch, 'label': label_patch}
            transformed = self.transform(data)
            image_patch = transformed['image']
            label_patch = transformed['label']
            
            # Convert MONAI MetaTensor to numpy
            image_patch = image_patch.as_tensor().numpy()
            label_patch = label_patch.as_tensor().numpy()
        
        # Convert to torch tensors
        image_tensor = torch.from_numpy(image_patch).float()  # (1, H, W)
        label_tensor = torch.from_numpy(label_patch).squeeze(0).long()  # (H, W)
        
        return image_tensor, label_tensor
    
    # Sliding Window Inference
    
    def get_sliding_window_patches(self, case_id, stride=None):
        """
        Extract all patches from a full case using a sliding window.
        
        Args:
            case_id: The case ID to extract patches from
            stride: Step size for sliding window (default: patch_size // 2)
        
        Returns:
            List of (image_patch, y_start, x_start) for each patch
        """
        if stride is None:
            stride = (self.patch_size[0] // 2, self.patch_size[1] // 2)
        
        # Load full case
        image_path = self.images_dir / f"{case_id}.npy"
        label_path = self.labels_dir / f"{case_id}.npy"
        
        image = np.load(image_path)
        label = np.load(label_path)
        
        patches = []
        num_slices = image.shape[2] if image.ndim == 3 else 1
        
        for slice_idx in range(num_slices):
            # Extract slice
            if image.ndim == 3:
                image_slice = image[:, :, slice_idx]
                label_slice = label[:, :, slice_idx]
            else:
                image_slice = image
                label_slice = label
            
            h, w = image_slice.shape
            patch_h, patch_w = self.patch_size
            stride_h, stride_w = stride
            
            # Slide window across the slice
            for y in range(0, h - patch_h + 1, stride_h):
                for x in range(0, w - patch_w + 1, stride_w):
                    # Extract patch
                    image_patch = image_slice[y:y+patch_h, x:x+patch_w]
                    label_patch = label_slice[y:y+patch_h, x:x+patch_w]
                    
                    # Add channel dimension
                    image_patch = image_patch[np.newaxis, :, :]  # (1, H, W)
                    label_patch = label_patch[np.newaxis, :, :]  # (1, H, W)
                    
                    patches.append({
                        'image': image_patch,
                        'label': label_patch,
                        'slice_idx': slice_idx,
                        'y_start': y,
                        'x_start': x,
                        'y_end': y + patch_h,
                        'x_end': x + patch_w
                    })
        
        print(f"Extracted {len(patches)} patches from case {case_id} "
              f"({num_slices} slices, stride={stride})")
        return patches
    
    def get_case_slices(self, case_id):
        """Get all slices for a specific case."""
        image_path = self.images_dir / f"{case_id}.npy"
        image = np.load(image_path)
        num_slices = image.shape[2] if image.ndim == 3 else 1
        return num_slices
    
    def get_case_shape(self, case_id):
        """Get the shape of a specific case."""
        image_path = self.images_dir / f"{case_id}.npy"
        image = np.load(image_path)
        return image.shape