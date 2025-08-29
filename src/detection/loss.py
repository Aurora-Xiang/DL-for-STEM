import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class DiceLoss(nn.Module):
    # Dice Loss = 1 - (2 * |A ∩ B|) / (|A| + |B|)
    # 其中A和B分别表示预测分割结果和真实分割结果，|A ∩ B|表示预测结果与真实结果重叠的像素数量，|A|和|B|分别表示预测结果和真实结果的像素数量。

    def __init__(self, eps=1e-7):
        super(DiceLoss, self).__init__()
        self.eps = eps

    def forward(self, logits, targets):
        num = targets.size(0)
        probs = torch.sigmoid(logits)
        targets = targets.reshape(num, -1)
        probs = probs.reshape(num, -1)
        intersection = (probs * targets).sum(1)
        dice = 2.0 * (intersection + self.eps) / (probs.sum(1) + targets.sum(1) + self.eps)
        loss = 1.0 - dice
        return loss.mean()
    
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets, multiclass: bool = False):
        loss = F.cross_entropy(inputs, targets, reduction='none', ignore_index=0) if multiclass else F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-loss)
        focal_loss = self.alpha * (1 - pt)**self.gamma * loss
        return focal_loss.mean()



def focal_loss(input, target, alpha=[0.2, 0.4, 0.4], gamma=2.0):
    """
    input: [batch, classes, height, width] - predictions from the network.
    target: [batch, height, width] - ground truth mask.
    alpha: list of weights for each class.
    gamma: focal loss focusing parameter.
    """
    # Ensure the input is a probability (you can remove this if your model already outputs softmax)
    input = F.softmax(input, dim=1) # torch.Size([b, 3, 256, 256])
    # Expand target to match the shape of input (e.g., (batch, n, n) -> (batch, classes, n, n))
    target_onehot = F.one_hot(target, num_classes=len(alpha)).permute(0, 3, 1, 2).float() # torch.Size([b, 3, 256, 256])
    # Compute the negative log likelihood
    nll_loss = -torch.log(input + 1e-8) # torch.Size([b, 3, 256, 256])
    # nll_loss = torch.exp(-input)
    # Compute the focal loss components
    fl = (1 - input) ** gamma * nll_loss  # torch.Size([b, 3, 256, 256])
    # Convert alpha list to tensor
    alpha_t = torch.tensor(alpha).view(-1, 1, 1).to(input.device) # torch.Size([3, 1, 1])
    # Multiply with alpha weights and target
    fl = alpha_t * target_onehot * fl # torch.Size([b, 3, 256, 256])
    # Sum over all dimensions and take the mean over the batch
    loss = fl.mean()
    
    return loss

def my_loss(logits, targets):
    return nn.BCEWithLogitsLoss()(logits, targets)*1.0 + \
            DiceLoss()(logits, targets)*0.1 + \
            FocalLoss()(logits, targets)*1.0


def dice_coeff(input: Tensor, target: Tensor, reduce_batch_first: bool = False, epsilon: float = 1e-6):
    # Average of Dice coefficient for all batches, or for a single mask
    assert input.size() == target.size()
    assert input.dim() == 3 or not reduce_batch_first

    sum_dim = (-1, -2) if input.dim() == 2 or not reduce_batch_first else (-1, -2, -3)

    inter = 2 * (input * target).sum(dim=sum_dim)
    sets_sum = input.sum(dim=sum_dim) + target.sum(dim=sum_dim)
    sets_sum = torch.where(sets_sum == 0, inter, sets_sum)

    dice = (inter + epsilon) / (sets_sum + epsilon)
    return dice.mean()


def multiclass_dice_coeff(input: Tensor, target: Tensor, reduce_batch_first: bool = False, epsilon: float = 1e-6):
    # Average of Dice coefficient for all classes
    return dice_coeff(input.flatten(0, 1), target.flatten(0, 1), reduce_batch_first, epsilon)


def dice_loss(input: Tensor, target: Tensor, multiclass: bool = False):
    # Dice loss (objective to minimize) between 0 and 1
    fn = multiclass_dice_coeff if multiclass else dice_coeff
    return 1 - fn(input, target, reduce_batch_first=True)

def mixed_loss(masks_pred: Tensor, true_masks: Tensor, target: Tensor, weight:Tensor, multiclass: bool = False):
    # masks_pred : (batch, classes, n, n)
    # true_masks : (batch, n, n)
    criterion = nn.CrossEntropyLoss(weight) if multiclass else nn.BCEWithLogitsLoss()
    dice_input = F.softmax(masks_pred, dim=1).float() if multiclass else F.sigmoid(masks_pred)
    # return  criterion(masks_pred, true_masks)*1.0 + \
    #         dice_loss(dice_input, target, multiclass) * 0.1 + \
    #         FocalLoss()(masks_pred, true_masks, multiclass)*1.0

    criterion_loss_value = criterion(masks_pred, true_masks)
    dice_loss_value = dice_loss(dice_input, target, multiclass)
    focal_loss_value = 10*focal_loss(masks_pred, true_masks,alpha=weight)
    mixed_loss_value = criterion_loss_value + dice_loss_value + focal_loss_value
    return mixed_loss_value, criterion_loss_value, dice_loss_value, focal_loss_value


