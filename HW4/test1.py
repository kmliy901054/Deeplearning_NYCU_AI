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
img = Image.open(TRAIN_IMAGE_PATH + train_df['id'][100] + '.png')
mask = Image.open(TRAIN_MASK_PATH + train_df['id'][100] + '.png')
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
    # --- Geometric transformations ---
    # This single function efficiently handles zooming, rotating, and shifting.
    # 'scale_limit=0.2' creates the zoom effect by scaling from 80% to 120%.
    A.ShiftScaleRotate(shift_limit=0.06, scale_limit=0.2, rotate_limit=30, p=0.8),
    
    # Randomly flip horizontally
    A.HorizontalFlip(p=0.5),
    # Randomly flip vertically
    A.VerticalFlip(p=0.5),

    # --- Image quality and color transformations ---
    # Randomly change brightness and contrast
    A.RandomBrightnessContrast(p=0.4),
    # Add Gaussian noise
    A.GaussNoise(p=0.2),

    # --- Final size transformations ---
    # Pad the image if ShiftScaleRotate made it smaller than 256x256
    A.PadIfNeeded(min_height=224, min_width=224, p=1.0),
    # Always take a 256x256 crop to ensure consistent output size
    A.RandomCrop(height=224, width=224),
])
########################################################################
#                           End of your code                           #
########################################################################


# For VAL
########################################################################
#  For validation/test we avoid strong augmentations that change labels #
########################################################################
transforms_val = A.Compose([
    A.PadIfNeeded(min_height=224, min_width=224, p=1.0)
])
########################################################################
#                           End of your code                           #
########################################################################


#datasets
train_set = BCSSDataset(TRAIN_IMAGE_PATH, TRAIN_MASK_PATH, X_train, mean, std, transforms_train)
val_set = BCSSDataset(VAL_IMAGE_PATH, VAL_MASK_PATH, X_val, mean, std, transforms_val)

#dataloader
batch_size= 8

train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_set, batch_size=1, shuffle=False)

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

class MedNeXtBlock(nn.Module):
    """
    實作 MedNeXt 架構圖中的核心 MedNeXt Block。
    結構: 深度卷積 -> GroupNorm -> 1x1卷積(升維) -> GELU -> 1x1卷積(降維) + 殘差連接
    """
    def __init__(self, in_channels, out_channels, kernel_size=7, expand_ratio=4):
        super().__init__()
        
        # 隱藏層的通道數，通常是輸入通道的 expand_ratio 倍
        hidden_dim = int(expand_ratio * in_channels)
        
        # 深度可分離卷積 (Depthwise Convolution)
        self.depthwise_conv = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            groups=in_channels, # 這是深度卷積的關鍵
        )
        
        # Group Normalization (GN)，圖中標示為 GNorm
        # 當 num_groups=1 時，效果類似於 Layer Normalization
        self.norm = nn.GroupNorm(num_groups=1, num_channels=in_channels)
        
        # 倒置瓶頸結構 (Inverted Bottleneck)
        self.pointwise_net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1), # Expansion: 1x1卷積升維
            nn.GELU(), # GELU 激活函數
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1), # Compression: 1x1卷積降維
        )
        
        # 殘差連接 (Shortcut)
        # 如果輸入和輸出通道數不同，則需要一個 1x1 卷積來匹配維度
        self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        shortcut = self.shortcut(x)
        x = self.depthwise_conv(x)
        x = self.norm(x)
        x = self.pointwise_net(x)
        return x + shortcut
    
class DoubleConv(nn.Module):
    """
    用兩個 MedNeXtBlock 來取代原來的 DoubleConv。
    """
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        
        self.double_conv = nn.Sequential(
            MedNeXtBlock(in_channels, mid_channels),
            MedNeXtBlock(mid_channels, out_channels)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """
    實作 MedNeXt 的下採樣區塊 (Down Block)。
    結構: 步長為2的深度卷積 -> GN -> 1x1升維 -> GELU -> 1x1降維
    """
    def __init__(self, in_channels, out_channels, expand_ratio=4):
        super().__init__()
        hidden_dim = int(expand_ratio * in_channels)
        
        self.down_block = nn.Sequential(
            # 步長為2的深度卷積，用於下採樣
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1, groups=in_channels),
            nn.GroupNorm(num_groups=1, num_channels=in_channels),
            # 倒置瓶頸
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1),
        )

    def forward(self, x):
        return self.down_block(x)
    
    
class Up(nn.Module):
    """
    實作 MedNeXt 的上採樣區塊 (2xUp Block)。
    結構: 轉置卷積 -> 與 Skip Connection 拼接 -> DoubleConv
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        # 轉置卷積，將特徵圖尺寸加倍，通道數減半
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        
        # 拼接後，輸入通道數為 in_channels，然後通過 DoubleConv 處理
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        # x1 是來自解碼器前一層的特徵圖，x2 是來自編碼器的 skip connection
        x1 = self.up(x1)
        
        # 確保尺寸一致 (處理奇數尺寸的情況)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        # 沿著通道維度拼接
        x = torch.cat([x2, x1], dim=1)
        
        return self.conv(x)
    
class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

# %%
class MednexNet(nn.Module):
    """UNet model with MedNeXt blocks"""
    def __init__(self, n_channels, n_classes):
        super(MednexNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes

        #############################################################
        #  implement the model according to the UNet architecture   #
        #############################################################
        # Encoder (Downsampling path)
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 1024) # Bottleneck

        # Decoder (Upsampling path)
        self.up1 = Up(1024, 512)
        self.up2 = Up(512, 256)
        self.up3 = Up(256, 128)
        self.up4 = Up(128, 64)
        self.outc = OutConv(64, n_classes)

    def forward(self, x):
        # Encoder path
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4) # Bottleneck features

        # Decoder path with skip connections
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits
        #############################################################
        #                   End of your code                        #
        #############################################################

# %%
model = MednexNet(n_channels=3, n_classes=3)
model.to(device)

# %%
import torchsummary
torchsummary.summary(model,(3,224,224))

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
def mIoU(pred_mask, mask, smooth=1e-10, n_classes=3, ignore_idx=0):
    """
    pred_mask: (B, C, H, W) logits
    mask:      (B, H, W)   int64 class ids
    return: 單一 batch 的 mean IoU (python float)
    """
    with torch.no_grad():

        probs = F.softmax(pred_mask, dim=1)
        preds = torch.argmax(probs, dim=1)
        preds = preds.contiguous().view(-1)
        mask  = mask.contiguous().view(-1)

        device = preds.device
        ious = []
        for cls in range(n_classes):
            pred_c = preds == cls
            label_c = mask == cls

            if label_c.long().sum().item() == 0: #no exist label in this loop
                ious.append(torch.tensor(float('nan'), device=device))
            else:

                #############################################################################################################
                #  Calculate the intersection of the true positive pixels for the current class                             #
                #  Calculate the union of the true positive and false negative pixels for the current class                 #
                #############################################################################################################
                intersect = (pred_c & label_c).sum()
                union = (pred_c | label_c).sum()
                #############################################################################################################
                #                                      End of your code                                                     #
                #############################################################################################################
                iou = (intersect + smooth) / (union + smooth)
                if cls != ignore_idx:
                    ious.append(iou)

        mean_iou = torch.nanmean(torch.stack(ious))
        return float(mean_iou.item())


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
    """
    Dice loss
    """

    def __init__(self):
        super(DiceLoss, self).__init__()

    def forward(self, inputs, targets, eps=1e-6):
        """
        Calculation of dice loss

        :param inputs: model predictions
        :param targets: target values
        :param eps: stability factor, defaults to 1e-6
        :return: loss value
        """
        #
        #######################################
        #        implement dice loss          #
        #######################################
        # 1. Convert model logits to probabilities using softmax.
        inputs = F.softmax(inputs, dim=1)

        # 2. Convert integer target masks to a one-hot representation.
        # The number of classes is taken from the channel dimension of the input.
        true_one_hot = F.one_hot(targets, num_classes=inputs.shape[1])
        # Reorder dimensions from (B, H, W, C) to (B, C, H, W) to match the input.
        true_one_hot = true_one_hot.permute(0, 3, 1, 2).float()

        # 3. Flatten the spatial dimensions (H, W) for easier calculation.
        inputs = inputs.flatten(start_dim=2)
        true_one_hot = true_one_hot.flatten(start_dim=2)

        # 4. Calculate the intersection (numerator term).
        # This is the sum of the element-wise product of predictions and true values.
        intersection = torch.sum(inputs * true_one_hot, dim=2)

        # 5. Calculate the denominator term.
        # This is the sum of probabilities in the prediction plus the sum of values in the true mask.
        denominator = torch.sum(inputs, dim=2) + torch.sum(true_one_hot, dim=2)

        # 6. Compute the Dice coefficient for each class and each item in the batch.
        # The formula is (2 * intersection) / (denominator). `eps` is added for stability.
        dice = (2.0 * intersection + eps) / (denominator + eps)
        #######################################
        #          End of your code           #
        #######################################
        return 1.0 - dice.mean()

# %% [markdown]
# # Training loop
# 
# Call train function in a loop.  
# Take a break and wait.

# %%
def get_lr(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']

def fit(epochs, model, train_loader, val_loader, criterion1, criterion2, optimizer, scheduler, patch=False):
    torch.cuda.empty_cache()
    train_losses = []
    test_losses = []
    val_iou = []; val_acc = []
    train_iou = []; train_acc = []
    lrs = []
    min_loss = np.inf
    decrease = 1 ; not_improve=0
    best_epoch = 0

    model.to(device)
    fit_time = time.time()
    for e in range(epochs):
        since = time.time()
        running_loss = 0
        accuracy = 0
        # ========================= MODIFICATION HERE =========================
        train_iou_scores = [] # 創建一個列表來收集訓練分數
        # ===================================================================

        #training loop
        model.train()
        for i, data in enumerate(tqdm(train_loader)):
            image, mask = data
            image = image.to(device, dtype=torch.float32)
            mask = mask.to(device, dtype=torch.long)
            
            output = model(image)
            loss = criterion1(output, mask) + criterion2(output, mask)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # ========================= MODIFICATION HERE =========================
            # 將每次的 mIoU 結果（可能是數字或 nan）加入列表
            train_iou_scores.append(mIoU(output, mask))
            # ===================================================================
            accuracy += pixel_accuracy(output, mask)
            
            lrs.append(get_lr(optimizer))
            scheduler.step()
            running_loss += loss.item()

        else:
            model.eval()
            test_loss = 0
            test_accuracy = 0
            # ========================= MODIFICATION HERE =========================
            val_iou_scores = [] # 創建一個列表來收集驗證分數
            # ===================================================================
            
            #validation loop
            with torch.no_grad():
                for i, data in enumerate(tqdm(val_loader)):
                    image, mask = data
                    image = image.to(device, dtype=torch.float32)
                    mask = mask.to(device, dtype=torch.long)
                    output = model(image)
                    
                    # ========================= MODIFICATION HERE =========================
                    # 將每次的 mIoU 結果加入列表
                    val_iou_scores.append(mIoU(output, mask))
                    # ===================================================================
                    test_accuracy += pixel_accuracy(output, mask)
                    
                    loss = criterion1(output, mask) + criterion2(output, mask)
                    test_loss += loss.item()

            # 計算 epoch 的最終平均指標
            # ========================= MODIFICATION HERE =========================
            final_train_iou = np.nanmean(train_iou_scores)
            final_val_iou = np.nanmean(val_iou_scores)
            # ===================================================================

            train_losses.append(running_loss/len(train_loader))
            test_losses.append(test_loss/len(val_loader))

            if min_loss > (test_loss/len(val_loader)):
                print('Loss Decreasing.. {:.3f} >> {:.3f} '.format(min_loss, (test_loss/len(val_loader))))
                min_loss = (test_loss/len(val_loader))
                decrease += 1
                print('saving model...')
                # ========================= MODIFICATION HERE =========================
                # 確保儲存模型時使用正確計算出的 final_val_iou
                torch.save(model, 'Unet-best_mIoU.pt')
                best_epoch = e
                print(f"with imou:{final_val_iou}")
                # ===================================================================
                    

            # 將最終計算出的平均指標存入 history
            # ========================= MODIFICATION HERE =========================
            val_iou.append(final_val_iou)
            train_iou.append(final_train_iou)
            # ===================================================================
            train_acc.append(accuracy/len(train_loader))
            val_acc.append(test_accuracy/ len(val_loader))
            print("Epoch:{}/{}..".format(e+1, epochs),
                  "Train Loss: {:.3f}..".format(running_loss/len(train_loader)),
                  "Val Loss: {:.3f}..".format(test_loss/len(val_loader)),
                  # ========================= MODIFICATION HERE =========================
                  "Train mIoU:{:.3f}..".format(final_train_iou),
                  "Val mIoU: {:.3f}..".format(final_val_iou),
                  # ===================================================================
                  "Train Acc:{:.3f}..".format(accuracy/len(train_loader)),
                  "Val Acc:{:.3f}..".format(test_accuracy/len(val_loader)),
                  "Time: {:.2f}m".format((time.time()-since)/60))

    history = {'train_loss' : train_losses, 'val_loss': test_losses,
               'train_miou' :train_iou, 'val_miou':val_iou,
               'train_acc' :train_acc, 'val_acc':val_acc,
               'lrs': lrs}
    print('Total time: {:.2f} m' .format((time.time()- fit_time)/60))
    print(f"best imou:{final_val_iou} at epoch {best_epoch}")
    return history

# %%
################################################################################
#     You can adjust those hyper parameters to loop for max_epochs times       #
################################################################################
max_lr = 1e-3
epoch = 10
weight_decay = 1e-4

criterion1 = nn.CrossEntropyLoss()
criterion2 = DiceLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=weight_decay)
sched = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr, epochs=epoch, steps_per_epoch=len(train_loader))

history = fit(epoch, model, train_loader, val_loader, criterion1, criterion2, optimizer, sched)
################################################################################
#                               End of your code                               #
################################################################################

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
model = torch.load('Unet-best_mIoU.pt')

# %%
class BCSSTestDataset(Dataset):

    def __init__(self, img_path, X, transform=None):
        self.img_path = img_path
        self.X = X
        self.transform = transform

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        img = cv2.imread(self.img_path + self.X[idx] + '.png')
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            aug = self.transform(image=img, mask=mask)
            img = Image.fromarray(aug['image'])

        if self.transform is None:
            img = Image.fromarray(img)

        return img

test_set = BCSSTestDataset(TEST_IMAGE_PATH, X_test)
print(len(test_set))

# %%
def predict_image(model, image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    model.eval()
    t = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    image = t(image)
    model.to(device); image=image.to(device)
    with torch.no_grad():

        image = image.unsqueeze(0)

        output = model(image)
        masked = torch.argmax(output, dim=1)
        masked = masked.cpu().squeeze(0)
    return masked

# %%
import pandas as pd
from tqdm import tqdm

data = []

for i in tqdm(range(len(test_set))):
    img = test_set[i]
    pred_mask = predict_image(model, img)
    index = i

    data.append({'index': index, 'pred_mask': pred_mask.numpy().tolist()})

df = pd.DataFrame(data)

df.to_csv('output.csv', index=False)


