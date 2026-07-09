import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np

class DiceLoss(nn.Module):
    def __init__(self, num_classes=3, smooth=1e-5):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth # prevents division by zero

    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=1)  # (B, C, H, W)
        targets_onehot = F.one_hot(targets, num_classes=self.num_classes)  # (B, H, W, C)
        targets_onehot = targets_onehot.permute(0, 3, 1, 2).float()  # (B, C, H, W)

        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets_onehot, dims)
        cardinality = torch.sum(probs + targets_onehot, dims)
        dice_per_class = (2. * intersection + self.smooth) / (cardinality + self.smooth)
        return 1. - dice_per_class.mean()


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma # down weights easy examples and focuses on hard ones
        self.alpha = torch.from_numpy(np.array(alpha)).float()  # optional per-class weight tensor

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.alpha, reduction='none')  # (B, H, W)
        pt = torch.exp(-ce)
        focal = ((1 - pt) ** self.gamma) * ce
        return focal.mean()


class CombinedLoss(nn.Module):
    def __init__(self, num_classes=3, ce_weight=0.5, dice_weight=0.2, focal_weight=0.3, class_weights=None, alpha=[1.0, 1.0, 1.0], gamma=2.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights)
        self.dice = DiceLoss(num_classes=num_classes)
        self.focal = FocalLoss(alpha=alpha, gamma=gamma)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight

    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets)
        dice_loss = self.dice(logits, targets)
        focal_loss = self.focal(logits, targets)
        total = (self.ce_weight * ce_loss +
                 self.dice_weight * dice_loss +
                 self.focal_weight * focal_loss)
        return total, {'ce': ce_loss.item(), 'dice': dice_loss.item(), 'focal': focal_loss.item()}