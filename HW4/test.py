# %% [markdown]
# # 2025 DL Lab4: Semantic Segmentation on BCSS

# %% [markdown]
# Before we start, please put **your name** and **SID** in following format: <br>
# Hi I'm 陸仁賈, 314831000.

# %% [markdown]
# **Your Answer:**    
# Hi I'm 王瑋琛, 314831017.

# %% [markdown]
# ## Overview
# 
# - Semantic segmentation is a computer vision task that aims to classify each pixel in an image into specific objects or regions.
# 
# - In this assignment, you will implement a segmentor to classify the specific types of breast cancer lesions.
# 
# - The segmentor implemented in this assignment is U-Net, and you are required to construct it from scratch
# 

# %% [markdown]
# ## Kaggle Competition
# Kaggle is an online community of data scientists and machine learning practitioners. Kaggle allows users to find and publish datasets, explore and build models in a web-based data-science environment, work with other data scientists and machine learning engineers, and enter competitions to solve data science challenges.
# 
# This assignment use kaggle to calculate your grade.  
# Please use this [**LINK**](https://www.kaggle.com/t/722cdf813c894c5ba56591628d7975db) to join the competition.

# %% [markdown]
# ## Unzip Data
# 
# Unzip BCSS.zip
# 
# + `train` : Contains all training images
# + `val` : Contains all validation images
# + `test` : Contains all test images
# + `train_mask` : Contains all masks for the training set
# + `val_mask` : Contains all masks for the validation set
# 
# The train set contains 26,760 images, the val set contains 5,429 images, and the test set contains 4,000 images.

# %% [markdown]
# # Import Libraries

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
import torchvision
import torch.nn.functional as F
from torch.autograd import Variable

from PIL import Image
import cv2
import albumentations as A

import time
import os
from tqdm import tqdm
seed = 1007
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

set_seed(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

# %% [markdown]
# # Preprocessing
# 
# #### Verify that the paths to the image and mask are correct, and plot the position of the mask on the image.
# 
# First, the code establishes DataFrames for the paths of training and validation images, including their corresponding mask paths.
# 
# Second, it presents the total number of images in both the training and validation sets.
# 
# Third, the code loads a sample training image and its associated mask, visually demonstrating the image and the applied mask in a graphical representation.

# %%
TRAIN_IMAGE_PATH = './BCSS_ori/train/'
VAL_IMAGE_PATH = './BCSS_ori/val/'
TRAIN_MASK_PATH = './BCSS_ori/train_mask/'
VAL_MASK_PATH = './BCSS_ori/val_mask/'

# %%
n_classes = 3

def create_df(IMAGE_PATH):
    name = []
    for dirname, _, filenames in os.walk(IMAGE_PATH):
        for filename in filenames:
            name.append(filename.split('.')[0])

    return pd.DataFrame({'id': name}, index = np.arange(0, len(name)))

train_df = create_df(TRAIN_IMAGE_PATH)
val_df = create_df(VAL_IMAGE_PATH)


print('Total Train Images: ', len(train_df))
print('Total Val Images: ', len(val_df))

# %%
X_train = train_df['id'].to_numpy()
X_val = val_df['id'].to_numpy()

# %%
img = Image.open(TRAIN_IMAGE_PATH + train_df['id'][122] + '.png')
mask = Image.open(TRAIN_MASK_PATH + train_df['id'][122] + '.png')
print('Image Size', np.asarray(img).shape)
print('Mask Size', np.asarray(mask).shape)


plt.imshow(img)
plt.imshow(mask, alpha=0.6)
plt.title('Picture with Mask Appplied')
plt.show()

# %% [markdown]
# # Loading the Dataset
# 
# Define the BCSSDataset for loading the dataset, where each sample comprises an image and its corresponding mask
# 
# Build a classs inherit `torch.utils.data.Dataset`.
#   
# Implement `__init__`, `__getitem__` and `__len__` 3 functions.  
# 
# Some operations could be there: setting location of dataset, the method of reading data, label of dataset or transform of dataset.
# 
# See [torch.utils.data.Dataset](https://pytorch.org/docs/stable/data.html#torch.utils.data.Dataset) for more details

# %%
class BCSSDataset(Dataset):

    def __init__(self, img_path, mask_path, X, mean, std, transform=None):
        self.img_path = img_path
        self.mask_path = mask_path
        self.X = X
        self.transform = transform
        self.mean = mean
        self.std = std

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        img = cv2.imread(self.img_path + self.X[idx] + '.png')
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(self.mask_path + self.X[idx] + '.png', cv2.IMREAD_GRAYSCALE)

        if self.transform is not None:
            aug = self.transform(image=img, mask=mask)
            img = Image.fromarray(aug['image'])
            mask = aug['mask']

        if self.transform is None:
            img = Image.fromarray(img)

        t = T.Compose([T.ToTensor(), T.Normalize(self.mean, self.std)])
        img = t(img)
        mask = torch.from_numpy(mask).long()

        return img, mask

# %% [markdown]
# ## Data augmentation
# 
# Data augmentation are techniques used to increase the amount of data by adding slightly modified copies of already existing data or newly created synthetic data from existing data.
# 
# PyTorch use `torchvision.transforms` to do data augmentation.
# [You can see all function here.](https://pytorch.org/vision/stable/transforms.html)

# %%
mean=[0.7235053112587964, 0.5135009610363608, 0.6964302968506128]
std=[0.19520524369269546, 0.24144351224890442, 0.16771530779512586]

# For TRAIN
########################################################################
#  TODO: use transforms.xxx method to do some data augmentation        #
#  This one is for training, find the composition to get better result #
########################################################################
transforms_train = A.Compose([
    # --- Basic geometric transforms ---
    A.Resize(224, 224),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),

    # --- Realistic tissue deformation ---
    # Corrected ElasticTransform (removed alpha_affine)
    A.ElasticTransform(p=0.3, alpha=120, sigma=120 * 0.05, border_mode=cv2.BORDER_CONSTANT),
    A.GridDistortion(p=0.3),

    # Corrected ShiftScaleRotate (removed value)
    A.ShiftScaleRotate(shift_limit=0.06, scale_limit=0.1, rotate_limit=15, p=0.7, border_mode=cv2.BORDER_CONSTANT),

    # --- Color and brightness transforms ---
    A.RandomBrightnessContrast(p=0.5),
    A.ColorJitter(brightness=0.2, contrast=0.2, p=0.5),
],seed=seed)
########################################################################
#                           End of your code                           #
########################################################################


# For VAL
########################################################################
#  For validation/test we avoid strong augmentations that change labels #
########################################################################
transforms_val = A.Compose([
    A.Resize(224, 224),
],seed=seed)
########################################################################
#                           End of your code                           #
########################################################################


#datasets
train_set = BCSSDataset(TRAIN_IMAGE_PATH, TRAIN_MASK_PATH, X_train, mean, std, transforms_train)
val_set = BCSSDataset(VAL_IMAGE_PATH, VAL_MASK_PATH, X_val, mean, std, transforms_val)

#dataloader
batch_size= 24
num_worker = 10

def seed_worker(worker_id):
    worker_seed = seed + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)

g = torch.Generator()
g.manual_seed(seed)

train_loader = DataLoader(
    train_set,
    batch_size=batch_size,
    shuffle=True,
    num_workers=num_worker,
    worker_init_fn=seed_worker,
    generator=g
)

val_loader = DataLoader(
    val_set,
    batch_size=1,
    shuffle=False,
    num_workers=num_worker
)

# %%
train_set[0]

# %% [markdown]
# # U-net
# 
# U-net is a fully convolution neural network for image semantic segmentation. Consist of encoder and decoder parts connected with skip connections. Encoder extract features of different spatial resolution (skip connections) which are used by decoder to define accurate segmentation mask. Use concatenation for fusing decoder blocks with skip connections.
# 
# 
# ![image](https://hackmd.io/_uploads/rJXtsY_Up.png)

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F


def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # (B, 1, 1, 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output

class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-5, data_format="channels_first"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape, )

    def forward(self, x, dummy_tensor=False):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x

class MedNeXtBlock(nn.Module):
    """
    【v3 修正版】
    - kernel_size 和 exp_r 改為可配置參數
    - 推薦預設值 exp_r=4, kernel_size=7
    """
    def __init__(self,
                 in_channels:int,
                 out_channels:int,
                 kernel_size:int=7,  # <--- 改為參數
                 exp_r:int=4,      # <--- 預設值改為 4
                 do_res:bool=True,
                 drop_path_rate:float=0.0
                 ):
        super().__init__()
        self.do_res = do_res
        conv = nn.Conv2d
        # kernel_size = 3 # <-- 移除硬編碼
        norm_type = 'group' # <-- 固化超參數

        self.conv1 = conv(
            in_channels = in_channels,
            out_channels = in_channels,
            kernel_size = kernel_size, # <--- 使用傳入的 kernel_size
            stride = 1,
            padding = kernel_size//2,
            groups = in_channels, # 預設為深度卷積
        )

        if norm_type=='group':
            self.norm = nn.GroupNorm(
                num_groups=in_channels,
                num_channels=in_channels
                )
        elif norm_type=='layer':
            self.norm = LayerNorm(
                normalized_shape=in_channels,
                data_format='channels_first'
                )
        elif norm_type=='BN':
            self.norm = nn.BatchNorm2d(
                in_channels
                )

        self.conv2 = conv(
            in_channels = in_channels,
            out_channels = exp_r*in_channels,
            kernel_size = 1,
            stride = 1,
            padding = 0
        )
        self.act = nn.GELU()

        self.conv3 = conv(
            in_channels = exp_r*in_channels,
            out_channels = out_channels,
            kernel_size = 1,
            stride = 1,
            padding = 0
        )
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()

    def forward(self, x):
        if self.do_res:
            residual = x
        
        x1 = self.conv1(x)
        x1 = self.act(self.conv2(self.norm(x1)))
        x1 = self.conv3(x1)
        x1 = self.drop_path(x1) 

        if self.do_res:
            x1 = residual + x1
        return x1


class MedNeXtDownBlock(MedNeXtBlock):
    """
    【v3 修正版】
    - 繼承 kernel_size 和 exp_r
    """
    def __init__(self, in_channels, out_channels, 
                 kernel_size:int=7, exp_r:int=4, do_res:bool=True,
                 drop_path_rate:float=0.0): 
        
        # 注意: MedNeXtBlock 本身的 do_res=False，殘差連接在 DownBlock 中完成
        # <--- 將參數傳遞給 super()，並確保 drop_rate=0
        super().__init__(in_channels, out_channels, kernel_size, exp_r, 
                         do_res=False, drop_path_rate=drop_path_rate) 
        
        conv = nn.Conv2d
        # kernel_size = 3 # <-- 移除硬編碼

        self.resample_do_res = do_res
        if do_res:
            self.res_conv = conv(
                in_channels = in_channels,
                out_channels = out_channels,
                kernel_size = 1,
                stride = 2
            )

        # 覆寫 conv1 為步進卷積 (strided convolution)
        self.conv1 = conv(
            in_channels = in_channels,
            out_channels = in_channels,
            kernel_size = kernel_size, # <--- 使用傳入的 kernel_size
            stride = 2,
            padding = kernel_size//2,
            groups = in_channels,
        )

    def forward(self, x):
        x1 = super().forward(x)
        if self.resample_do_res:
            res = self.res_conv(x)
            x1 = x1 + res
        return x1


class MedNeXtUpBlock(MedNeXtBlock):
    """
    【v3 修正版】
    - 繼承 kernel_size 和 exp_r
    """
    def __init__(self, in_channels, out_channels, 
                 kernel_size:int=7, exp_r:int=4, do_res:bool=True,
                 drop_path_rate:float=0.0): # <--- 接收參數
        
        # <--- 將參數傳遞給 super()，並確保 drop_rate=0
        super().__init__(in_channels, out_channels, kernel_size, exp_r, 
                         do_res=False, drop_path_rate=drop_path_rate)
        
        conv = nn.ConvTranspose2d
        # kernel_size = 3 # <-- 移除硬編碼

        self.resample_do_res = do_res
        if do_res:
            self.res_conv = conv(
                in_channels = in_channels,
                out_channels = out_channels,
                kernel_size = 1,
                stride = 2,
                output_padding = 1
                )

        # 覆寫 conv1 為轉置卷積
        self.conv1 = conv(
            in_channels = in_channels,
            out_channels = in_channels,
            kernel_size = kernel_size,
            stride = 2,
            padding = kernel_size//2,
            groups = in_channels,
            output_padding = 1
        )

    def forward(self, x):
        x1 = super().forward(x)
        if self.resample_do_res:
            res = self.res_conv(x)
            x1 = x1 + res
        return x1

class OutBlock(nn.Module):
    """ 官方 OutBlock (已改為 1x1 卷積) """
    def __init__(self, in_channels, n_classes):
        super().__init__()
        self.conv_out = nn.Conv2d(in_channels, n_classes, kernel_size=1)

    def forward(self, x):
        return self.conv_out(x)

# %%
class UNet_MedNeXt_DS(nn.Module):
    """
    【v3 修正版】: 
    - 將 kernel_size 和 exp_r 提升為可配置參數
    - 推薦使用 k=7, exp_r=4
    """
    def __init__(self, n_channels, n_classes,
                 dims:tuple=(64, 128, 256, 512, 1024), 
                 kernel_size:int=7,
                 exp_r:int=4,      
                 do_res:bool=True ,
                 drop_path_rate:float=0.2 
                 ):

        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes

        # --- Encoder ---
        self.inc = nn.Sequential(
            MedNeXtBlock(n_channels, dims[0], kernel_size, exp_r, False, drop_path_rate),
            MedNeXtBlock(dims[0], dims[0], kernel_size, exp_r, True, drop_path_rate)
        )

        self.downs = nn.ModuleList()
        for i in range(len(dims) - 1):
            self.downs.append(
                # <--- 【修正】在這裡傳入 drop_path_rate
                MedNeXtDownBlock(dims[i], dims[i+1], kernel_size, exp_r, do_res, drop_path_rate)
            )

        # --- Bridge ---
        self.bridge = nn.Sequential(
            MedNeXtBlock(dims[-1], dims[-1], kernel_size, exp_r, True, drop_path_rate),
            MedNeXtBlock(dims[-1], dims[-1], kernel_size, exp_r, True, drop_path_rate),
        )

        # <--- 【修正】以下所有模組均傳入 drop_path_rate
        self.up1 = MedNeXtUpBlock(dims[4], dims[3], kernel_size, exp_r, do_res, drop_path_rate)
        self.conv1 = MedNeXtBlock(dims[4], dims[3], kernel_size, exp_r, False, drop_path_rate)

        self.up2 = MedNeXtUpBlock(dims[3], dims[2], kernel_size, exp_r, do_res, drop_path_rate)
        self.conv2 = MedNeXtBlock(dims[3], dims[2], kernel_size, exp_r, False, drop_path_rate)

        self.up3 = MedNeXtUpBlock(dims[2], dims[1], kernel_size, exp_r, do_res, drop_path_rate)
        self.conv3 = MedNeXtBlock(dims[2], dims[1], kernel_size, exp_r, False, drop_path_rate)

        self.up4 = MedNeXtUpBlock(dims[1], dims[0], kernel_size, exp_r, do_res, drop_path_rate)
        self.conv4 = MedNeXtBlock(dims[1], dims[0], kernel_size, exp_r, False, drop_path_rate)

        # --- Output Blocks for Deep Supervision ---
        self.out_final = OutBlock(dims[0], n_classes)
        self.out_ds3 = OutBlock(dims[1], n_classes)
        self.out_ds2 = OutBlock(dims[2], n_classes)

    def forward(self, x):
        # --- Encoder ---
        skips = []
        x1 = self.inc(x)
        skips.append(x1) # dims[0]

        xi = x1
        for down_block in self.downs:
            xi = down_block(xi)
            skips.append(xi) # dims[1]...dims[4]

        # --- Bridge ---
        bridge_out = self.bridge(skips.pop()) # 使用 dims[4]

        # --- Decoder ---
        d1 = self.up1(bridge_out)
        d1 = self.conv1(torch.cat([d1, skips.pop()], dim=1)) # pop dims[3]

        d2 = self.up2(d1)
        d2 = self.conv2(torch.cat([d2, skips.pop()], dim=1)) # pop dims[2]

        d3 = self.up3(d2)
        d3 = self.conv3(torch.cat([d3, skips.pop()], dim=1)) # pop dims[1]

        d4 = self.up4(d3)
        d_final = self.conv4(torch.cat([d4, skips.pop()], dim=1)) # pop dims[0]

        # --- Outputs ---
        logits_final = self.out_final(d_final)

        if self.training:
            logits_ds3 = self.out_ds3(d3)
            logits_ds2 = self.out_ds2(d2)

            logits_ds3 = F.interpolate(logits_ds3, size=x.shape[2:], mode='bilinear', align_corners=False)
            logits_ds2 = F.interpolate(logits_ds2, size=x.shape[2:], mode='bilinear', align_corners=False)

            return [logits_final, logits_ds3, logits_ds2]
        else:
            return logits_final

# %%
model = UNet_MedNeXt_DS(n_channels=3, n_classes=3).to(device)

# %%
import torchsummary
torchsummary.summary(model,(3,224,224),16)

# %% [markdown]
# # Training
# 
# In this section, you will implement some functions in your training loop. There are several crucial functions you need to implement:
# 
# - Pixel Accuracy: Pixel Accuracy measures the percentage of correctly predicted pixels out of the total pixels in the image
# 
# - mIoU (Mean Intersection over Union): mIoU evaluates the spatial overlap between the predicted and ground truth segmentation masks for multiple classes.
# 
# - Dice Loss: Dice Loss quantifies the dissimilarity between the predicted and ground truth masks, emphasizing the agreement between the two masks
# 
# Try to use labeled data design and train a segmentor (Unet) from scratch to predict the mask of a breast cancer lesions image.

# %%
def pixel_accuracy(output, mask):
    with torch.no_grad():
        #############################################################################################################
        #  1. Convert the output to class predictions using argmax after applying softmax                           #
        #  2. Create a tensor of binary values indicating correct predictions                                       #
        #  3. Calculate accuracy by dividing the number of correct predictions by the total number of predictions   #
        #############################################################################################################
        preds = torch.argmax(output, dim=1)

        correct_pixels = (preds == mask).sum()

        total_pixels = mask.nelement()

        accuracy = correct_pixels.item() / total_pixels
        #############################################################################################################
        #                                      End of your code                                                     #
        #############################################################################################################
    return accuracy

# %% [markdown]
# ## mIoU
# 
# mean Intersection over Union (mIoU), a metric used to evaluate the performance of a segmentation model. It takes predicted masks and ground truth masks as input, computes the IoU for each class, and returns the average IoU across all classes.
# 
# ![image](https://hackmd.io/_uploads/SkLIbhFL6.png)

# %%
def mIoU(pred_mask, mask, n_classes=3, ignore_class=0):
    """
    For batch input, calculates per-image mIoU and averages across the batch.
    """
    with torch.no_grad():
        probs = F.softmax(pred_mask, dim=1)
        preds = torch.argmax(probs, dim=1)  # (B, H, W)

        batch_size = preds.shape[0]
        batch_miou_scores = []

        # Calculate mIoU for each image in the batch (per-image averaging)
        for b in range(batch_size):
            pred_img = preds[b]  # (H, W)
            mask_img = mask[b]   # (H, W)

            iou_list = []

            for cls in range(n_classes):
                pred_c = (pred_img == cls)
                label_c = (mask_img == cls)

                intersection = (pred_c & label_c).sum().float()
                union = (pred_c | label_c).sum().float()

                # Skip if union is 0 (class doesn't exist in both GT and Pred)
                if union == 0:
                    continue

                iou = intersection / union

                if cls != ignore_class:
                    iou_list.append(iou)

            # Calculate mIoU for this image
            if len(iou_list) > 0:
                img_miou = torch.stack(iou_list).mean()
                batch_miou_scores.append(img_miou)

        # Return mean of per-image mIoU scores
        if len(batch_miou_scores) > 0:
            return float(torch.stack(batch_miou_scores).mean().item())
        else:
            return 0.0



# %% [markdown]
# ## Dice Loss
# 
# Dice loss is based on Sørensen-Dice coefficient. It measures the overlap between the predicted and target segmentation masks. Dice loss provides a differentiable and smooth measure of segmentation accuracy.
# 
# ${DiceLoss}(y, \bar p) = 1 - \cfrac{(2y\bar p + \epsilon)}{(y + \bar p + \epsilon)}$
# 
# - $y$ represents the ground truth mask.
# - $\bar p$ represents the predicted mask.
# - $\epsilon$ is a small constant added for numerical stability.

# %%
class DiceLoss(nn.Module):
    def __init__(self):
        super(DiceLoss, self).__init__()

    def forward(self, inputs, targets, eps=1e-6):
        num_classes = inputs.shape[1]
        if targets.dtype != torch.long:
            targets = targets.long()

        probs = F.softmax(inputs, dim=1)
        targets_one_hot = F.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2).float()

        # 修改 .view 為 .flatten
        probs = probs.flatten(start_dim=1)
        targets_one_hot = targets_one_hot.flatten(start_dim=1)

        intersection = (probs * targets_one_hot).sum(dim=1)
        union = probs.sum(dim=1) + targets_one_hot.sum(dim=1)
        dice = (2.0 * intersection + eps) / (union + eps)
        return 1.0 - dice.mean()

# %%
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, ignore_index=None, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.reduction = reduction

    def forward(self, inputs, targets):
        # inputs: (B, C, H, W), targets: (B, H, W)
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', ignore_index=self.ignore_index)

        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt)**self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# %%
'''
import torch
import torch.nn as nn
import torch.optim as optim
from torch_lr_finder import LRFinder
import matplotlib.pyplot as plt

# --- 1. 重新實例化模型 (使用你最終決定的模型，例如 UNet_MedNeXt_DS) ---
# 確保 n_channels 和 n_classes 正確
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_for_lrfind = UNet_MedNeXt_DS(n_channels=3, n_classes=3).to(device)

# --- 2. 定義損失函數 (使用與訓練時相同的組合) ---
criterion1 = nn.CrossEntropyLoss()
criterion2 = DiceLoss() # 確保 DiceLoss 類別已定義且包含 eps=1e-6
# 假設訓練時 alpha=1.0 (你可以根據 fit 函數的實際情況調整)
current_alpha_for_lrfind = 1.0
combined_criterion = lambda output, mask: (
    # 如果輸出是列表 (來自深度監督的訓練模式)，只使用第一個元素 (最高解析度輸出)
    (2.0 - current_alpha_for_lrfind) * criterion1(output[0], mask) +
    current_alpha_for_lrfind * criterion2(output[0], mask)
) if isinstance(output, list) else (
    # 如果輸出不是列表 (例如在 eval 模式下)，則正常計算
    (2.0 - current_alpha_for_lrfind) * criterion1(output, mask) +
    current_alpha_for_lrfind * criterion2(output, mask)
)

# --- 3. 重新實例化優化器 ---
# 使用與訓練時相同的優化器類型 (AdamW)，但學習率先設為一個非常小的值
start_lr = 1e-8 # 非常小的起始學習率
WEIGHT_DECAY = 1e-4 # 與你訓練時設定一致
optimizer_for_lrfind = optim.AdamW(model_for_lrfind.parameters(), lr=start_lr, weight_decay=WEIGHT_DECAY)

# --- 4. 實例化 LRFinder ---
# 注意：torch-lr-finder 本身不直接內建 GradScaler 的支持。
# 為了簡化 LR Finder 過程並避免 GradScaler 交互的複雜性，
# 我們通常在運行 LR Finder 時 *暫時不使用 AMP*。
# 找到的學習率對於 AMP 訓練仍然是一個很好的起點。
lr_finder = LRFinder(model_for_lrfind, optimizer_for_lrfind, combined_criterion, device=device)

# --- 5. 運行範圍測試 (Range Test) ---
print("開始執行學習率範圍測試...")
# end_lr: 學習率測試的上限，通常 1 或 10 就足夠看到損失發散
# num_iter: 迭代次數，根據你的 train_loader 大小調整，通常 100-200 次足夠
# step_mode: "exp" 指數增長，能更快探索不同數量級
# smooth_f: 平滑損失曲線，有助於觀察趨勢
# diverge_th: 損失超過初始損失多少倍時停止測試，防止跑太久或 NaN 污染結果
lr_finder.range_test(train_loader, end_lr=1, num_iter=150, step_mode="exp", smooth_f=0.05, diverge_th=5)
print("學習率範圍測試完成。")

# --- 6. 繪製結果並找到建議學習率 ---
# 繪製學習率（log scale） vs 損失圖
lr_finder.plot(log_lr=True)
plt.show() # 顯示圖表

# (可選) 獲取損失下降最快的點 (通常是一個好的參考點)
# 你也可以從圖上手動選擇一個損失仍在下降且較平穩區間的學習率
try:
    # 嘗試自動找到建議值 (可能需要調整 skip_start 和 skip_end)
    suggested_lr, _ = lr_finder.suggestion()
    print(f"LR Finder 建議的學習率 (基於最陡峭梯度): {suggested_lr:.2E}")
except Exception as e:
    print(f"自動尋找建議學習率時出錯: {e}. 請從圖表中手動選擇。")
    suggested_lr = None # 設為 None 或手動指定

# 找到損失最低點的學習率 (通常太高了，不建議直接使用)
try:
    min_loss_lr = lr_finder.history['lr'][lr_finder.history['loss'].index(lr_finder.best_loss)]
    print(f"損失最低點的學習率約為: {min_loss_lr:.2E}")
except:
     min_loss_lr = None


# --- 7. (重要) 重置狀態 ---
# 如果你想在同一個腳本中繼續用 model_for_lrfind 和 optimizer_for_lrfind 進行訓練 (不建議)，需要重置
# 更好的做法是為正式訓練重新創建模型和優化器
lr_finder.reset()

# --- 8. 後續步驟 ---
print("\n--- 後續步驟 ---")
print("1. 仔細觀察上面繪製的 'Learning Rate vs Loss' 圖。")
print("2. 找到損失下降最快，且仍然處於下降趨勢的學習率範圍。通常建議選擇這個範圍內偏低一點的值，或者使用 LR Finder 自動建議的值。")
print(f"3. 將找到的合適學習率 (例如 {suggested_lr:.2E} 或稍低的值) 作為你正式訓練時 OneCycleLR 的 `max_lr` (或 AdamW 的初始 `lr`，如果你不用 OneCycleLR)。")
print("4. 在正式的 `fit` 函數訓練循環中，**務必重新啟用 AMP (autocast 和 GradScaler)** 並考慮加入**梯度裁剪 (gradient clipping)** 來進一步增加訓練穩定性。")
'''

# %% [markdown]
# # Training loop
# 
# Call train function in a loop.  
# Take a break and wait.

# %%
import time
import os
from tqdm.notebook import tqdm
import torch
from torch.cuda.amp import autocast, GradScaler 

def get_lr(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']


def fit(epochs, model, train_loader, val_loader, criterion1, criterion2, optimizer, scheduler,
        checkpoint_path_latest='latest_checkpoint.pth',
        checkpoint_path_best='best_miou_checkpoint.pth',
        patience_early_stop=30,
        ds_weights=(1.0, 0.4, 0.2) 
       ):

    torch.cuda.empty_cache()
    train_losses = []
    test_losses = []
    val_iou = []; val_acc = []
    train_iou = []; train_acc = []
    lrs = []
    max_imou = 0.0
    start_epoch = 0
    best_epoch = 0


    scaler = torch.amp.GradScaler()
    current_alpha = 1.0

    if os.path.exists(checkpoint_path_latest):
        print(f"載入最新的 checkpoint: {checkpoint_path_latest}")
        checkpoint = torch.load(checkpoint_path_latest, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        if 'best_miou' in checkpoint:
            max_imou = checkpoint['best_miou']
        if 'best_epoch' in checkpoint:
            best_epoch = checkpoint['best_epoch']
        print(f"從 epoch {start_epoch} 恢復訓練，目前最佳 Val mIoU: {max_imou:.4f}")
    else:
        print("未找到 checkpoint，從頭開始訓練。")

    fit_time = time.time()

    for e in range(start_epoch, epochs):
        since = time.time()
        running_loss = 0
        accuracy = 0
        train_iou_scores = []



        print(f"loss function = {2.0 - current_alpha:.2f}*CE + {current_alpha:.2f}*DC (DS weights: {ds_weights})")

        model.train()
        progress_bar = tqdm(train_loader, desc=f"Epoch {e+1}/{epochs}")
        for i, data in enumerate(progress_bar):
            image, mask = data
            image = image.to(device, dtype=torch.float32)
            mask = mask.to(device, dtype=torch.long)

            optimizer.zero_grad()

            with torch.amp.autocast(device_type='cuda'):
                outputs_list = model(image)

                loss_final = (2.0-current_alpha) * criterion1(outputs_list[0], mask) + current_alpha * criterion2(outputs_list[0], mask)
                loss_ds3   = (2.0-current_alpha) * criterion1(outputs_list[1], mask) + current_alpha * criterion2(outputs_list[1], mask)
                loss_ds2   = (2.0-current_alpha) * criterion1(outputs_list[2], mask) + current_alpha * criterion2(outputs_list[2], mask)

                loss = ds_weights[0] * loss_final + ds_weights[1] * loss_ds3 + ds_weights[2] * loss_ds2

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) 
            scaler.step(optimizer)
            scaler.update()

            scheduler.step()

            output_final_detached = outputs_list[0].detach()
            train_iou_scores.append(mIoU(output_final_detached, mask))
            accuracy += pixel_accuracy(output_final_detached, mask)


            current_lr = get_lr(optimizer)
            lrs.append(current_lr)

            if not torch.isnan(loss):
                running_loss += loss.item()
            progress_bar.set_postfix(loss=f'{loss.item():.4f}', lr=f'{current_lr:.6f}')

        model.eval() 
        test_loss = 0
        test_accuracy = 0
        val_iou_scores = []

        with torch.no_grad():
            for i, data in enumerate(tqdm(val_loader, desc="Validating")):
                image, mask = data
                image = image.to(device, dtype=torch.float32)
                mask = mask.to(device, dtype=torch.long)

                with torch.amp.autocast(device_type='cuda'):

                    output = model(image)

                    loss = (2.0-current_alpha) * criterion1(output, mask) + current_alpha * criterion2(output, mask)


                val_iou_scores.append(mIoU(output.detach(), mask))
                test_accuracy += pixel_accuracy(output.detach(), mask)

                if not torch.isnan(loss):
                    test_loss += loss.item()


        epoch_train_loss = running_loss / len(train_loader)
        epoch_val_loss = test_loss / len(val_loader)

        final_train_iou = np.nanmean(train_iou_scores) if train_iou_scores else 0.0
        final_val_iou = np.nanmean(val_iou_scores) if val_iou_scores else 0.0

        train_losses.append(epoch_train_loss)
        test_losses.append(epoch_val_loss)
        val_iou.append(final_val_iou)
        train_iou.append(final_train_iou)
        train_acc.append(accuracy/len(train_loader))
        val_acc.append(test_accuracy/len(val_loader))

        print("Epoch:{}/{}..".format(e+1, epochs),
              "Train Loss: {:.3f}..".format(epoch_train_loss),
              "Val Loss: {:.3f}..".format(epoch_val_loss),
              "Train mIoU:{:.3f}..".format(final_train_iou),
              "Val mIoU: {:.3f}..".format(final_val_iou),  
              "Train Acc:{:.3f}..".format(accuracy/len(train_loader)), 
              "Val Acc:{:.3f}..".format(test_accuracy/len(val_loader)),
              "Time: {:.2f}m".format((time.time()-since)/60))

        checkpoint_latest = {
            'epoch': e + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_miou': max_imou,
            'best_epoch': best_epoch
        }
        torch.save(checkpoint_latest, checkpoint_path_latest)

        if final_val_iou >= max_imou: 
           if final_val_iou > max_imou + 1e-6: 
                max_imou = final_val_iou
                best_epoch = e + 1
                print(f'*** 新的最佳 Val mIoU: {max_imou:.4f} at epoch {best_epoch} ***')
                checkpoint_best = {
                    'epoch': best_epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_miou': max_imou,
                    'val_loss': epoch_val_loss,
                }
                torch.save(checkpoint_best, checkpoint_path_best)
                print(f"最佳的 checkpoint 已儲存至 {checkpoint_path_best}")
           else:
               best_epoch = e + 1
               print(f'Val mIoU ({final_val_iou:.4f}) 未顯著超過目前最佳 ({max_imou:.4f})，僅更新 best_epoch 為 {best_epoch}')

        if (e + 1) - best_epoch > patience_early_stop:
            print(f"Early stopping triggered at epoch {e+1}. Best Val mIoU was {max_imou:.4f} at epoch {best_epoch}.")
            break

    history = {'train_loss' : train_losses, 'val_loss': test_losses,
               'train_miou' :train_iou, 'val_miou':val_iou,
               'train_acc' :train_acc, 'val_acc':val_acc,
               'lrs': lrs}
    print('Total time: {:.2f} m'.format((time.time()- fit_time)/60))
    print(f"訓練完成。最佳 Val mIoU: {max_imou:.4f} 出現在 epoch {best_epoch}")
    return history

# %%
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import OneCycleLR 

TOTAL_EPOCHS = 100        
SUGGESTED_LR = 2.5e-4   
WEIGHT_DECAY = 1e-4     

criterion1 = nn.CrossEntropyLoss()
criterion2 = DiceLoss() 

optimizer = torch.optim.AdamW(model.parameters(), lr=SUGGESTED_LR, weight_decay=WEIGHT_DECAY)

scheduler = OneCycleLR(
    optimizer,
    max_lr=SUGGESTED_LR,
    epochs=TOTAL_EPOCHS,
    steps_per_epoch=len(train_loader), 
    pct_start=0.3, 
    div_factor=25,
    final_div_factor=1e4 
)

history = fit(
    epochs=TOTAL_EPOCHS,
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    criterion1=criterion1,
    criterion2=criterion2,
    optimizer=optimizer,
    scheduler=scheduler, 
    checkpoint_path_latest='mednext_ds_latest.pth',
    checkpoint_path_best='mednext_ds_best_miou.pth', 
    patience_early_stop=30,
    ds_weights=(1.0, 0.4, 0.2) 
)


# %% [markdown]
# #### Visualize accuracy and loss

# %%
def plot_loss(history):
    plt.plot(history['val_loss'], label='val', marker='o')
    plt.plot( history['train_loss'], label='train', marker='o')
    plt.title('Loss per epoch'); plt.ylabel('loss');
    plt.xlabel('epoch')
    plt.legend(), plt.grid()
    plt.show()

def plot_score(history):
    plt.plot(history['train_miou'], label='train_mIoU', marker='*')
    plt.plot(history['val_miou'], label='val_mIoU',  marker='*')
    plt.title('Score per epoch'); plt.ylabel('mean IoU')
    plt.xlabel('epoch')
    plt.legend(), plt.grid()
    plt.show()

def plot_acc(history):
    plt.plot(history['train_acc'], label='train_accuracy', marker='*')
    plt.plot(history['val_acc'], label='val_accuracy',  marker='*')
    plt.title('Accuracy per epoch'); plt.ylabel('Accuracy')
    plt.xlabel('epoch')
    plt.legend(), plt.grid()
    plt.show()

# %%
plot_loss(history)
plot_score(history)
plot_acc(history)

# %% [markdown]
# ### Predict Result
# 
# Predict the labesl based on testing set. Upload to [Kaggle](https://www.kaggle.com/t/722cdf813c894c5ba56591628d7975db).
# 
# **How to upload**
# 
# 1. Click the folder icon in the left hand side of Colab.
# 2. Right click "result.csv". Select "Download"
# 3. To kaggle. Click "Submit Predictions"
# 4. Upload the result.csv
# 5. System will automaticlaly calculate the accuracy of 50% dataset and publish this result to leaderboard.

# %%
TEST_IMAGE_PATH = './BCSS_ori/test/'

# %%
test_df = create_df(TEST_IMAGE_PATH)

# %%
X_test = test_df['id'].to_numpy()

# %%
model = UNet_MedNeXt_DS(n_channels=3, n_classes=3).to(device)
checkpoint = torch.load('mednext_ds_best_miou.pth', map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])


# %%
class BCSSDataset(Dataset):
    def __init__(self, img_path, mask_path, X, mean, std):
        self.img_path = img_path
        self.mask_path = mask_path
        self.X = X
        self.mean = mean
        self.std = std

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        img = cv2.imread(self.img_path + self.X[idx] + '.png')
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        t = T.Compose([T.ToTensor(), T.Normalize(self.mean, self.std)])
        img = t(img)
        return img, self.X[idx]

test_set = BCSSDataset(TEST_IMAGE_PATH, None, X_test, mean, std)

# %%
def predict_image(model, image):
    model.eval()
    model.to(device); image=image.to(device)
    with torch.no_grad():
        image = image.unsqueeze(0)
        output = model(image)
        masked = torch.argmax(output, dim=1)
        masked = masked.cpu().squeeze(0)
    return masked

# %%
class ParticipantVisibleError(Exception):
    pass

def calculate_miou_per_image(pred_mask, gt_mask, ignore_class=None, n_classes=3):
    pred_mask = np.array(pred_mask)
    gt_mask = np.array(gt_mask)
    iou_list = []
    for cls in range(n_classes):
        pred_c = (pred_mask == cls)
        gt_c = (gt_mask == cls)
        intersection = np.logical_and(pred_c, gt_c).sum()
        union = np.logical_or(pred_c, gt_c).sum()
        if union == 0:
            continue
        iou = intersection / union
        if ignore_class is None or cls != ignore_class:
            iou_list.append(iou)
    if len(iou_list) > 0:
        return np.mean(iou_list)
    else:
        return np.nan

def score(solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str, ignore_class: int = 0) -> float:
    solution = solution.sort_values(row_id_column_name).reset_index(drop=True)
    submission = submission.sort_values(row_id_column_name).reset_index(drop=True)
    if not solution[row_id_column_name].equals(submission[row_id_column_name]):
        raise ParticipantVisibleError("Row IDs in solution and submission do not match")
    del solution[row_id_column_name]
    del submission[row_id_column_name]
    if 'pred_mask' not in solution.columns or 'pred_mask' not in submission.columns:
        raise ParticipantVisibleError("Solution and submission must have 'pred_mask' column")
    n_samples = len(solution)
    if n_samples != len(submission):
        raise ParticipantVisibleError(f"Solution has {n_samples} samples but submission has {len(submission)} samples")
    miou_scores = []
    for i in range(n_samples):
        try:
            gt_mask_str = solution.iloc[i]['pred_mask']
            pred_mask_str = submission.iloc[i]['pred_mask']
            gt_mask = np.array(ast.literal_eval(gt_mask_str))
            pred_mask = np.array(ast.literal_eval(pred_mask_str))
            if gt_mask.shape != pred_mask.shape:
                raise ParticipantVisibleError(f"Sample {i}: GT shape {gt_mask.shape} != Pred shape {pred_mask.shape}")
            miou = calculate_miou_per_image(pred_mask, gt_mask, ignore_class=ignore_class)
            if not np.isnan(miou):
                miou_scores.append(miou)
        except Exception as e:
            raise ParticipantVisibleError(f"Error processing sample {i}: {str(e)}")
    if len(miou_scores) > 0:
        final_score = np.mean(miou_scores)
        return float(final_score)
    else:
        raise ParticipantVisibleError("No valid mIoU scores calculated")

def superpixel_floodfill(original_image, pred_mask, n_segments=200, compactness=10, threshold=0.6):
    superpixels = slic(original_image, n_segments=n_segments, compactness=compactness, start_label=1)
    refined_mask = pred_mask.copy()
    for sp_label in np.unique(superpixels):
        mask_indices = (superpixels == sp_label)
        pixels_in_superpixel = pred_mask[mask_indices]
        if pixels_in_superpixel.size == 0:
            continue
        counts = np.bincount(pixels_in_superpixel)
        if len(counts) == 0:
            continue
        dominant_class = counts.argmax()
        ratio = counts[dominant_class] / pixels_in_superpixel.size
        if ratio > threshold:
            refined_mask[mask_indices] = dominant_class
    return refined_mask

# %%
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
import ast
import cv2
from skimage.segmentation import slic
from PIL import Image
import torchvision.transforms as T


solution_data = []
submission_data = []

VAL_IMAGE_PATH = './BCSS_ori/val/'

print("正在對驗證集進行預測，並套用後處理...")

with torch.no_grad():
    for i in tqdm(range(len(val_set))):

        image_tensor, gt_mask_tensor = val_set[i]

        # ========================= [MODIFIED] 讀取原始影像 =========================

        filename = X_val[i] 
        original_img = cv2.imread(VAL_IMAGE_PATH + filename + '.png')
        original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
        # =======================================================================

        # 進行預測
        output = model(image_tensor.unsqueeze(0).to(device))
        initial_pred_mask = torch.argmax(output, dim=1).squeeze().cpu().numpy()

        # ========================= [MODIFIED] 應用後處理演算法 =========================
        refined_pred_mask = superpixel_floodfill(
            original_image=original_img,
            pred_mask=initial_pred_mask,
            n_segments=50,    
            compactness=30,  
            threshold=0.5    
        )
        # =======================================================================

        gt_mask_np = gt_mask_tensor.cpu().numpy()

        str_pred_mask = str(refined_pred_mask.tolist())
        str_gt_mask = str(gt_mask_np.tolist())

        # 加入 list
        submission_data.append({'index': i, 'pred_mask': str_pred_mask})
        solution_data.append({'index': i, 'pred_mask': str_gt_mask})

# 4. 建立 DataFrame
submission_df = pd.DataFrame(submission_data)
solution_df = pd.DataFrame(solution_data)

print("\n資料準備完成，開始計算分數...")

final_score = score(solution=solution_df, submission=submission_df, row_id_column_name='index', ignore_class=0)

print("\n--- 評估結果 (已套用後處理) ---")
print(f"您的模型在驗證集上的 Kaggle mIoU 分數為: {final_score:.6f}")

# %%
import pandas as pd
from tqdm import tqdm
import cv2
import torch
import numpy as np
from skimage.segmentation import slic



data = []
TEST_IMAGE_PATH = './BCSS_ori/test/'

print("正在對測試集進行預測並執行後處理...")
for i in tqdm(range(len(test_set))):

    img_tensor, filename = test_set[i]

    original_img = cv2.imread(TEST_IMAGE_PATH + filename + '.png')
    original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

    initial_pred_mask = predict_image(model, img_tensor)
    initial_pred_mask_np = initial_pred_mask.numpy()


    refined_pred_mask = superpixel_floodfill(
        original_image=original_img,
        pred_mask=initial_pred_mask_np,
        n_segments=50,       
        compactness=30,     
        threshold=0.5      
    )

    data.append({'index': filename, 'pred_mask': refined_pred_mask.tolist()})

print("正在儲存結果到 output.csv...")
df = pd.DataFrame(data)
df.to_csv('output.csv', index=False)
print("完成！現在你可以上傳 output.csv 到 Kaggle。")

# %%
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.segmentation import slic
from skimage.util import img_as_float
import random

# --- 確保您的 notebook 中的必要函數和變數已經定義 ---
# 我們會在這裡重新定義，以確保此儲存格可以獨立運作

def superpixel_floodfill(original_image, pred_mask, n_segments=50, compactness=30, threshold=0.5):
    """對預測遮罩應用 Superpixel Floodfill 精煉演算法。"""
    image_float = img_as_float(original_image)
    superpixels = slic(image_float, n_segments=n_segments, compactness=compactness, start_label=1)
    refined_mask = pred_mask.copy()
    for sp_label in np.unique(superpixels):
        mask_indices = (superpixels == sp_label)
        pixels_in_superpixel = pred_mask[mask_indices]
        if pixels_in_superpixel.size == 0:
            continue
        counts = np.bincount(pixels_in_superpixel)
        if len(counts) == 0:
            continue
        dominant_class = counts.argmax()
        ratio = counts[dominant_class] / pixels_in_superpixel.size
        if ratio > threshold:
            refined_mask[mask_indices] = dominant_class
    return refined_mask

color_map = {0: (0, 0, 0), 1: (0, 255, 0), 2: (255, 0, 0)}

def mask_to_rgb(mask, color_map):
    """將索引遮罩轉換為 RGB 影像以便顯示。"""
    rgb_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for key, value in color_map.items():
        rgb_mask[mask == key] = value
    return rgb_mask

def predict_image(model, image_tensor):
    """使用模型進行預測並返回 NumPy 格式的遮罩。"""
    model.eval()
    with torch.no_grad():
        image_tensor = image_tensor.unsqueeze(0).to(device)
        output = model(image_tensor)
        masked = torch.argmax(output, dim=1)
        masked = masked.cpu().squeeze(0)
    return masked.numpy()


try:
    # 1. 載入您訓練好的模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.load('Unet-best_mIoU.pt', map_location=device, weights_only=False)
    model.eval()
    print("模型 'Unet-best_mIoU.pt' 加載成功。")

    random_idx = random.randint(0, len(X_val) - 1)
    image_id = X_val[random_idx]
    print(f"正在檢驗影像: {image_id}.png")

    original_img_path = f"{VAL_IMAGE_PATH}{image_id}.png"
    gt_mask_path = f"{VAL_MASK_PATH}{image_id}.png"

    original_img = cv2.imread(original_img_path)
    original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    gt_mask = cv2.imread(gt_mask_path, cv2.IMREAD_GRAYSCALE)


    img_tensor, _ = val_set[random_idx]

    initial_pred_mask = predict_image(model, img_tensor)

    refined_pred_mask = superpixel_floodfill(
        original_image=original_img,
        pred_mask=initial_pred_mask
    )
    gt_mask_rgb = mask_to_rgb(gt_mask, color_map)
    initial_pred_rgb = mask_to_rgb(initial_pred_mask, color_map)
    refined_pred_rgb = mask_to_rgb(refined_pred_mask, color_map)

    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    fig.suptitle(f" (image: {image_id}.png)", fontsize=16)

    axes[0, 0].imshow(original_img)
    axes[0, 0].set_title("(Original Image)")
    axes[0, 0].axis('off')

    axes[0, 1].imshow(gt_mask_rgb)
    axes[0, 1].set_title("(Ground Truth)")
    axes[0, 1].axis('off')

    axes[1, 0].imshow(initial_pred_rgb)
    axes[1, 0].set_title("(brfore)")
    axes[1, 0].axis('off')

    axes[1, 1].imshow(refined_pred_rgb)
    axes[1, 1].set_title("(after)")
    axes[1, 1].axis('off')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

except (NameError, FileNotFoundError) as e:
    print(f"執行時發生錯誤: {e}")
    print("\n請確保您已經在 notebook 前面的儲存格中成功執行了以下操作：")
    print("1. 定義了 `val_set`, `X_val`, `VAL_IMAGE_PATH`, `VAL_MASK_PATH`。")
    print("2. 成功訓練並儲存了 `Unet-best_mIoU.pt` 模型檔案。")


