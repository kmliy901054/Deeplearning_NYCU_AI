# %% [markdown]
# # 2025 DL Lab7: Image Generation

# %% [markdown]
# Before we start, please put **your name** and **SID** in following format: <br>
# Hi I'm 陸仁賈, 314831000.

# %% [markdown]
# **Your Answer:**    
# Hi I'm XXX, XXXXXXXXXX.

# %% [markdown]
# ## Overview
# This assignment focuses on implementing a deep generative model to synthesize high-quality floral images using the **Oxford Flowers102 dataset**. 
# 
# The objective is to train the model to capture fine-grained features and complex textures inherent in the data distribution. 
# 
# To quantitatively measure the performance, the **Fréchet Inception Distance (FID)** is employed as the primary metric, assessing both the fidelity and diversity of the generated samples against the real training data.

# %% [markdown]
# ## Kaggle Competition
# Kaggle is an online community of data scientists and machine learning practitioners. Kaggle allows users to find and publish datasets, explore and build models in a web-based data-science environment, work with other data scientists and machine learning engineers, and enter competitions to solve data science challenges.
# 
# This assignment use kaggle to calculate your grade.  
# Please use this [**LINK**](https://www.kaggle.com/t/5bc3c73fc48947d19661212b05146a3c) to join the competition.

# %% [markdown]
# ## Unzip resized_flowers102.zip
# 
# This file contains the Flowers102 dataset cropped to a 64x64 resolution, intended for the final FID score calculation. 
# 
# It comprises a total of **8,189** images.

# %%
#%matplotlib inline
import random
import torch.nn as nn
import torch.nn.parallel
import torch.optim as optim 
import torch.utils.data
import torchvision.utils as vutils
import torch
import numpy as np
import os
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision
import matplotlib.pyplot as plt
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# Set random seed for reproducibility
manualSeed = 0
#manualSeed = random.randint(1, 10000) # use if you want new results
print("Random Seed: ", manualSeed)
random.seed(manualSeed)
torch.manual_seed(manualSeed)
torch.use_deterministic_algorithms(True) # Needed for reproducible results

os.environ['KMP_DUPLICATE_LIB_OK']='True'

# %%
# Number of workers for dataloader
workers = 16

# Batch size during training
batch_size = 64

# Spatial size of training images. All images will be resized to this size using a transformer.
image_size = 64

# Number of channels in the training images. For color images this is 3
nc = 3

# Size of z latent vector (i.e. size of generator input)
nz = 100

# Size of feature maps in generator
ngf = 128

# Size of feature maps in discriminator
ndf = 128

# Number of training epochs
num_epochs = 2500

# Learning rate for optimizers
lr = 0.0002

# Number of GPUs available. Use 0 for CPU mode.
ngpu = 1

# Number of times to update the critic before updating the generator
n_critic = 1  

# Weight clipping range
clip_value = 0.01  

# %%
from torch.utils.data import ConcatDataset

##########################################################################
# TODO: Define the data transformation pipeline.                         #
# You need to implement a Compose pipeline that includes:                #
# 1. Resizing images to the target size(64*64).                          #
# 2. Applying data augmentation techniques to increase dataset diversity #
# 3. Converting images to Tensor.                                        #
# 4. Normalizing the pixel values to the range [-1, 1].                  #
##########################################################################

transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.RandomHorizontalFlip(), # 增加數據擴增
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) # 歸一化到 [-1, 1]
])

##########################################################################
#                            End of your code                            #
##########################################################################


trainset = torchvision.datasets.Flowers102(root='./data', split='test', transform=transform, download=True)
testset = torchvision.datasets.Flowers102(root='./data', split='train', transform=transform, download=True)
validdataset = torchvision.datasets.Flowers102(root='./data', split='val', transform=transform, download=True)
dataset = ConcatDataset([trainset, testset, validdataset])

dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers)

print("訓練集樣本數量:", len(dataset))

# %%
# Decide which device we want to run on
device = torch.device("cuda:0" if (torch.cuda.is_available() and ngpu > 0) else "cpu")

# Plot some training images
real_batch = next(iter(dataloader))
plt.figure(figsize=(8,8))
plt.axis("off")
plt.title("Training Images")
plt.imshow(np.transpose(vutils.make_grid(real_batch[0].to(device)[:64], padding=2, normalize=True).cpu(),(1,2,0)))

# %% [markdown]
# ## Initialize parameters of Generator and Discriminator
# This step for initializing the parameters of the generator and discriminator.
# And define the structure of the dcGAN.

# %%
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        # [修改] 改用 Orthogonal 初始化，這能讓深層網路的訊號更容易傳遞
        nn.init.orthogonal_(m.weight.data, gain=1.0)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F

class NoiseInjection(nn.Module):
    def __init__(self, channel):
        super().__init__()
        # 初始化權重為 0，這樣訓練初期不會受噪聲干擾
        self.weight = nn.Parameter(torch.zeros(1, channel, 1, 1))

    def forward(self, image):
        # image shape: [batch, channel, height, width]
        batch, _, height, width = image.shape
        
        # 生成單通道的隨機噪聲 [batch, 1, height, width]
        noise = torch.randn(batch, 1, height, width, device=image.device)
        
        # 將噪聲乘上權重後加到原圖上 (廣播機制會自動處理 channel 維度)
        return image + self.weight * noise

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F

class SLE(nn.Module):
    def __init__(self, c_in, c_out):
        super(SLE, self).__init__()
        # c_in: 低解析度層的通道數
        # c_out: 高解析度層的通道數
        self.main = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_in, c_out, kernel_size=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(c_out, c_out, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x_high, x_low):
        # x_high: 高解析度特徵圖
        # x_low: 低解析度特徵圖
        module_input = x_low
        x_low = self.main(x_low)
        return x_high * x_low

# 生成器的上採樣區塊 (Up-sampling Block)
class GenBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(GenBlock, self).__init__()
        
        # 第一層卷積與處理
        self.up = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False)
        self.noise1 = NoiseInjection(out_channels) # <--- 加入 Noise Injection
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act1 = nn.LeakyReLU(0.2, inplace=True)
        
        # 第二層卷積與處理
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.noise2 = NoiseInjection(out_channels) # <--- 加入 Noise Injection
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act2 = nn.LeakyReLU(0.2, inplace=True)
        
    def forward(self, x):
        h = self.up(x)
        
        h = self.conv1(h)
        h = self.noise1(h) # 注入噪聲
        h = self.bn1(h)
        h = self.act1(h)
        
        h = self.conv2(h)
        h = self.noise2(h) # 注入噪聲
        h = self.bn2(h)
        h = self.act2(h)
        
        return h

# %%
# Generator Code

class Generator(nn.Module):
    def __init__(self, ngpu):
        super(Generator, self).__init__()
        self.ngpu = ngpu
        self.main = nn.Sequential(
            # Input is Z (latent vector), going into a convolution
            nn.ConvTranspose2d( nz, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
            
            #############################################################################
            # TODO: Implement the Upsampling Blocks.                                    #
            # You need to progressively increase the spatial size of the feature maps   #
            # while decreasing the number of channels.                                  #
            # The goal is to reach a feature map size compatible with the final output. #
            #############################################################################
            # Input shape: (ngf*8) x 4 x 4
            # Upsample to (ngf*4) x 8 x 8
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            
            # Upsample to (ngf*2) x 16 x 16
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            
            # Upsample to (ngf) x 32 x 32
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),

            #############################################################################
            #                             End of your code                              #
            #############################################################################

            # Final output layer
            # State size: (ngf) x 32 x 32 -> (nc) x 64 x 64
            nn.ConvTranspose2d( ngf, nc, 4, 2, 1, bias=False),
            nn.Tanh()
        )

    def forward(self, input):
        return self.main(input)

# %%
class Discriminator(nn.Module):
    def __init__(self, ngpu):
        super(Discriminator, self).__init__()
        self.ngpu = ngpu
        self.main = nn.Sequential(
            # Input is (nc) x 64 x 64
            nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            
            #############################################################################
            # TODO: Implement the Downsampling Blocks.                                  #
            # You need to progressively decrease the spatial size of the feature maps   #
            # while increasing the number of channels to extract features.              #
            #############################################################################
            
            # State size: (ndf) x 32 x 32 -> (ndf*2) x 16 x 16
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),

            # State size: (ndf*2) x 16 x 16 -> (ndf*4) x 8 x 8
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),

            # State size: (ndf*4) x 8 x 8 -> (ndf*8) x 4 x 4
            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),

            #############################################################################
            #                             End of your code                              #
            #############################################################################

            # Final classification layer
            # State size: (ndf*8) x 4 x 4 -> 1
            nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, input):
        return self.main(input)

# %%
import copy
import torch
import torch.nn.functional as F


def DiffAugment(x, policy='color,translation'):
    if 'color' in policy:
        x = apply_color(x)
    if 'translation' in policy:
        x = apply_translation(x)
    if 'cutout' in policy:
        x = apply_cutout(x)
    return x

def apply_color(x):
    if x.size(0) == 0: return x
    batch, channels, height, width = x.shape
    # 隨機調整亮度、對比度
    brightness = torch.rand(batch, 1, 1, 1, device=x.device) * 0.5 + 0.75
    contrast = torch.rand(batch, 1, 1, 1, device=x.device) * 0.5 + 0.75
    
    x = x * brightness
    x = x * contrast + (1 - contrast) * 0.0 
    return x

def apply_translation(x, ratio=0.125):
    if x.size(0) == 0: return x
    batch, channels, height, width = x.shape
    shift_x, shift_y = int(width * ratio + 0.5), int(height * ratio + 0.5)
    translation_x = torch.randint(-shift_x, shift_x + 1, size=[batch, 1, 1], device=x.device)
    translation_y = torch.randint(-shift_y, shift_y + 1, size=[batch, 1, 1], device=x.device)
    grid_batch, grid_x, grid_y = torch.meshgrid(
        torch.arange(batch, device=x.device),
        torch.arange(height, device=x.device),
        torch.arange(width, device=x.device),
        indexing='ij'
    )
    grid_x = torch.clamp(grid_x + translation_x, 0, height - 1)
    grid_y = torch.clamp(grid_y + translation_y, 0, width - 1)
    x_pad = F.pad(x, [1, 1, 1, 1, 0, 0, 0, 0])
    x = x_pad.permute(0, 2, 3, 1).contiguous()[grid_batch, grid_x + 1, grid_y + 1].permute(0, 3, 1, 2)
    return x

def apply_cutout(x, ratio=0.5):
    if x.size(0) == 0: return x
    batch, _, height, width = x.shape
    cutout_size = int(width * ratio + 0.5)
    offset_x = torch.randint(0, width + (1 - cutout_size % 2), size=[batch, 1, 1], device=x.device)
    offset_y = torch.randint(0, height + (1 - cutout_size % 2), size=[batch, 1, 1], device=x.device)
    grid_batch, grid_x, grid_y = torch.meshgrid(
        torch.arange(batch, device=x.device),
        torch.arange(cutout_size, device=x.device),
        torch.arange(cutout_size, device=x.device),
        indexing='ij'
    )
    grid_x = torch.clamp(grid_x + offset_x - cutout_size // 2, 0, width - 1)
    grid_y = torch.clamp(grid_y + offset_y - cutout_size // 2, 0, height - 1)
    mask = torch.ones(batch, width, height, device=x.device)
    mask[grid_batch, grid_x, grid_y] = 0
    return x * mask.unsqueeze(1)

class EMA:
    def __init__(self, model, decay=0.999):
        self.model = copy.deepcopy(model)
        self.model.eval()
        self.decay = decay
        
    def update(self, model):
        with torch.no_grad():
            msd = model.state_dict()
            esd = self.model.state_dict()
            for key in msd:
                esd[key] = self.decay * esd[key] + (1 - self.decay) * msd[key]
                
    def get_model(self):
        return self.model

# %%
class FastGenerator(nn.Module):
    def __init__(self, nz=100, ngf=64, nc=3):
        super(FastGenerator, self).__init__()
        
        # 初始層: z -> 4x4
        self.init_size = 4
        self.l1 = nn.Sequential(
            nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # 4x4 -> 8x8
        self.up1 = GenBlock(ngf * 8, ngf * 4)
        # 8x8 -> 16x16
        self.up2 = GenBlock(ngf * 4, ngf * 2)
        # 16x16 -> 32x32
        self.up3 = GenBlock(ngf * 2, ngf * 1)
        # 32x32 -> 64x64
        self.up4 = GenBlock(ngf * 1, ngf // 2)

        # 輸出層
        self.out = nn.Sequential(
            nn.Conv2d(ngf // 2, nc, 3, 1, 1, bias=False),
            nn.Tanh()
        )

        # SLE 跳躍連接
        # 連接 4x4 層 到 32x32 層
        self.sle1 = SLE(ngf * 8, ngf * 1)
        # 連接 8x8 層 到 64x64 層
        self.sle2 = SLE(ngf * 4, ngf // 2)

    def forward(self, z):
        # z: (batch, nz, 1, 1)
        out4 = self.l1(z)            # 4x4
        out8 = self.up1(out4)        # 8x8
        out16 = self.up2(out8)       # 16x16
        
        out32 = self.up3(out16)      # 32x32
        out32 = self.sle1(out32, out4) # SLE: 4x4 -> 32x32
        
        out64 = self.up4(out32)      # 64x64
        out64 = self.sle2(out64, out8) # SLE: 8x8 -> 64x64
        
        img = self.out(out64)
        return img

# %%
import torch.nn.utils as utils
class DecBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DecBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class FastDiscriminator(nn.Module):
    def __init__(self, ndf=64, nc=3, im_size=64):
        super(FastDiscriminator, self).__init__()
        

        def sn_conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False):
            return nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        

        self.down1 = nn.Sequential(
            sn_conv2d(nc, ndf, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        # 32x32 -> 16x16
        self.down2 = nn.Sequential(
            sn_conv2d(ndf, ndf * 2, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        # 16x16 -> 8x8 (Decoder 將從這裡分支出來)
        self.down3 = nn.Sequential(
            sn_conv2d(ndf * 2, ndf * 4, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        # 8x8 -> 4x4
        self.down4 = nn.Sequential(
            sn_conv2d(ndf * 4, ndf * 8, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Real/Fake Logit Head (移除 Sigmoid，因使用 Hinge Loss)
        self.logits = nn.Sequential(
            sn_conv2d(ndf * 8, 1, 4, 1, 0),
        )
        
        # Reconstruction Decoder (Simple Decoder)
        # 注意：Decoder 部分通常不需要加 Spectral Norm，因為它不是判別任務
        # 但有些變體也會加，這裡維持原樣不加 SN 以保持生成能力
        self.decoder_part = nn.Sequential(
            DecBlock(ndf * 4, ndf * 2), # -> 32x32
            DecBlock(ndf * 2, ndf),     # -> 64x64
            nn.Conv2d(ndf, nc, 3, 1, 1, bias=False),
            nn.Tanh()
        )

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2) 
        d4 = self.down4(d3)
        
        # 判別器輸出 (Logits)
        adv_logits = self.logits(d4).view(-1, 1).squeeze(1)
        
        # 解碼器輸出 (Reconstruction)
        recon_img = self.decoder_part(d3)
        
        return adv_logits, recon_img

# %%
def compute_r1_loss(discriminator, real_imgs):
    real_imgs.requires_grad = True
    
    # 只需要計算 logits，不需要 recon
    d_logits, _ = discriminator(real_imgs)
    
    d_logits_sum = d_logits.sum()
    
    # 計算梯度: d(logits)/d(real_imgs)
    grad_d = torch.autograd.grad(
        outputs=d_logits_sum,
        inputs=real_imgs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]
    
    grad_d = grad_d.reshape(grad_d.size(0), -1)
    grad_penalty = grad_d.norm(2, dim=1).pow(2).mean()
    
    return grad_penalty

# %% [markdown]
# ## Training Step

# %%
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as vutils
import torchvision.transforms as T
from pytorch_fid import fid_score
import shutil
import time
import os
import csv
import torch.nn.functional as F
from torch.amp import autocast, GradScaler

# --- 基礎設定 ---
resized_folder_path = './resized_flowers102/'
temp_gen_folder = './TEMP_GEN_IMG/'
log_csv_path = './training_log.csv'

if not os.path.exists(temp_gen_folder):
    os.makedirs(temp_gen_folder)

# 初始化 Log
with open(log_csv_path, mode='w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Epoch', 'D_Loss', 'G_Loss', 'FID', 'LR', 'Time_Sec'])

# --- 超參數 (針對 64x64 小圖優化) ---
if 'nz' not in locals(): nz = 100
if 'num_epochs' not in locals(): num_epochs = 200
r1_gamma = 0.2          # 改為 0.2 (原本 10.0 太大了，會導致模糊)
d_reg_every = 16        # 每 16 步算一次 R1
lambda_recon = 1.0      # 重建損失權重
r1_loss_factor = r1_gamma / 2 * d_reg_every * 1.0

# --- 模型初始化 ---
# 確保您的 FastGenerator 和 FastDiscriminator 類別已經定義
netG = FastGenerator(nz=nz, ngf=ngf, nc=3).to(device)
netD = FastDiscriminator(ndf=ndf, nc=3, im_size=64).to(device)
netG.apply(weights_init)
netD.apply(weights_init)

netG_ema = EMA(netG, decay=0.999)

# 優化器 (使用 TTUR 設定)
optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(0.5, 0.999))
optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(0.5, 0.999))

# 排程器 (Cosine Annealing)
schedulerG = optim.lr_scheduler.CosineAnnealingLR(optimizerG, T_max=num_epochs, eta_min=1e-5)
schedulerD = optim.lr_scheduler.CosineAnnealingLR(optimizerD, T_max=num_epochs, eta_min=1e-5)

scaler = GradScaler()
best_fid = float('inf')
img_list = []
fixed_noise = torch.randn(64, nz, 1, 1, device=device)

print(f"Starting Training... Batch Size: {batch_size}, R1 Gamma: {r1_gamma}")

# --- 訓練迴圈 ---
for epoch in range(num_epochs):
    epoch_start_time = time.time()
    netG.train()
    netD.train()
    
    for i, data in enumerate(dataloader, 0):
        real_imgs = data[0].to(device)
        b_size = real_imgs.size(0)
        
        # ---------------------
        #  1. 更新判別器 (Discriminator)
        # ---------------------
        netD.zero_grad()
        
        with autocast('cuda'):
            # [DiffAugment] 對真實圖片做增強
            aug_real_imgs = DiffAugment(real_imgs, policy='color,translation,cutout')
            
            # D Forward (Real)
            pred_real, recon_real = netD(aug_real_imgs)
            
            # Hinge Loss (Real): max(0, 1 - D(x))
            loss_d_real = F.relu(1.0 - pred_real).mean()
            
            # 生成假圖片
            noise = torch.randn(b_size, nz, 1, 1, device=device)
            fake_imgs = netG(noise)
            
            # [DiffAugment] 對假圖片做增強
            aug_fake_imgs = DiffAugment(fake_imgs, policy='color,translation,cutout')
            
            # D Forward (Fake)
            pred_fake, _ = netD(aug_fake_imgs.detach())
            
            # Hinge Loss (Fake): max(0, 1 + D(G(z)))
            loss_d_fake = F.relu(1.0 + pred_fake).mean()
            
            # 重建損失 (Reconstruction Loss)
            # 確保尺寸一致 (FastGAN 的 Decoder 輸出通常是 32x32 或 64x64)
            if recon_real.shape[2:] != aug_real_imgs.shape[2:]:
                real_imgs_recon = F.interpolate(aug_real_imgs, size=recon_real.shape[2:], mode='area')
            else:
                real_imgs_recon = aug_real_imgs
                
            loss_reconstruction = F.mse_loss(recon_real, real_imgs_recon)
            
            # D 總損失
            loss_d_basic = loss_d_real + loss_d_fake + (lambda_recon * loss_reconstruction)

        scaler.scale(loss_d_basic).backward()
        
        # Lazy R1 Regularization (每 16 步執行一次)
        if i % d_reg_every == 0:
            real_imgs.requires_grad = True
            with autocast('cuda'):
                # R1 必須算在「原始未增強」的圖片上
                pred_real_loc, _ = netD(real_imgs)
                outputs = pred_real_loc.sum()
            
            grads = torch.autograd.grad(
                outputs=scaler.scale(outputs),
                inputs=real_imgs,
                create_graph=True,
                retain_graph=True,
                only_inputs=True
            )[0]
            
            inv_scale = 1. / scaler.get_scale()
            grads = grads * inv_scale
            
            with autocast('cuda'):
                grad_penalty = grads.pow(2).sum([1, 2, 3])
                r1_loss = grad_penalty.mean() * r1_loss_factor
            
            scaler.scale(r1_loss).backward()

        scaler.step(optimizerD)
        scaler.update()
        
        # ---------------------
        #  2. 更新生成器 (Generator)
        # ---------------------
        netG.zero_grad()
        
        with autocast('cuda'):
            # 重新生成假圖 (為了梯度流)
            fake_imgs_g = netG(noise)
            # [DiffAugment]
            aug_fake_imgs_g = DiffAugment(fake_imgs_g, policy='color,translation,cutout')
            
            # D Forward (Fake)
            pred_fake_g, _ = netD(aug_fake_imgs_g)
            
            # G Hinge Loss: -D(G(z))
            loss_g = -pred_fake_g.mean()
        
        scaler.scale(loss_g).backward()
        scaler.step(optimizerG)
        scaler.update()
        
        # [重要] 更新 EMA 模型
        netG_ema.update(netG)

    # ---------------------
    #  3. Epoch 結束: 評估與存檔
    # ---------------------
    schedulerD.step()
    schedulerG.step()
    current_lr = optimizerG.param_groups[0]['lr']
    
    print(f'\nEpoch [{epoch}/{num_epochs}] finished. LR: {current_lr:.6f} | D_Loss: {loss_d_basic.item():.4f} G_Loss: {loss_g.item():.4f}')
    
    # 存檔視覺化
    if (epoch % 10 == 0) or (epoch == num_epochs - 1):
        with torch.no_grad():
            # 使用 EMA 模型生成展示圖片
            net_gen_eval = netG_ema.get_model()
            fake_vis = net_gen_eval(fixed_noise).detach().cpu()
        img_list.append(vutils.make_grid(fake_vis, padding=2, normalize=True))

    # 計算 FID (使用 EMA 模型)
    print('Computing FID...')
    net_gen_eval = netG_ema.get_model()
    net_gen_eval.eval()
    
    fid_value = 0.0
    try:
        with torch.no_grad():
            n_generate = 8189
            noise_fid = torch.randn(n_generate, nz, 1, 1, device=device)
            batch_gen = 1000 
            generated_imgs = []
            for b in range(0, n_generate, batch_gen):
                end = min(b + batch_gen, n_generate)
                with autocast('cuda'):
                    fake_batch = net_gen_eval(noise_fid[b:end])
                generated_imgs.append(fake_batch.float().cpu())
            
            full_fake = torch.cat(generated_imgs, dim=0)

            if os.path.exists(temp_gen_folder):
                shutil.rmtree(temp_gen_folder)
            os.makedirs(temp_gen_folder)

            trans = T.Compose([T.Normalize(mean=[-1, -1, -1], std=[2, 2, 2]), T.ToPILImage()])
            for idx in range(full_fake.size(0)):
                img = trans(full_fake[idx])
                img.save(os.path.join(temp_gen_folder, f'fake_{idx}.png'))

        fid_value = fid_score.calculate_fid_given_paths(
            [resized_folder_path, temp_gen_folder], 
            batch_size=256, 
            device=device, 
            dims=2048, 
            num_workers=8
        )
        print(f'Epoch {epoch} FID: {fid_value:.4f}')

        if fid_value < best_fid:
            best_fid = fid_value
            print(f"New Best FID: {best_fid:.4f} (Saved Model)")
            # 儲存最佳模型 (EMA)
            torch.save(net_gen_eval.state_dict(), './model_weight/best_netG.pth')
            torch.save(netD.state_dict(), './model_weight/best_netD.pth')
            
    except Exception as e:
        print(f"Error calculating FID: {e}")
        fid_value = -1

    # 寫入 Log
    epoch_duration = time.time() - epoch_start_time
    with open(log_csv_path, mode='a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([epoch, loss_d_basic.item(), loss_g.item(), fid_value, current_lr, epoch_duration])

    netG.train()

print(f"Training finished. Best FID: {best_fid}")

# %% [markdown]
# ## Create fake dataset for calculating FID scores
# FID scores use to evaluate the similarity between two datasets.

# %%
# Generate new images and save them

# 1. 定義最佳權重路徑
weights_path = './model_weight/best_netG.pth'

# 2. 載入最佳權重 (Load Best Weights)
if os.path.exists(weights_path):
    # map_location 確保在單卡或 CPU 上也能載入
    state_dict = torch.load(weights_path, map_location=device)
    # 處理 DataParallel 可能造成的 key 差異 (如果有 module. 前綴)
    if list(state_dict.keys())[0].startswith('module.') and not isinstance(netG, nn.DataParallel):
        # 移除 'module.' 前綴
        new_state_dict = {k[7:]: v for k, v in state_dict.items()}
        netG.load_state_dict(new_state_dict)
    else:
        netG.load_state_dict(state_dict)
        
    print(f"Successfully loaded best weights from: {weights_path}")
else:
    print("Warning: Best weights not found! Using current model weights instead.")

# 3. 開始生成
noise = torch.randn(8189, nz, 1, 1, device=device)

netG.eval()
with torch.no_grad():
    fake = netG(noise)

# 4. 存檔
output_dir = './GENIMG/'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 為了加速，把 Transform 定義移到迴圈外
transform = T.Compose([T.Normalize(mean=[-1, -1, -1], std=[2, 2, 2]), T.ToPILImage()])

print("Saving generated images...")
for j in range(fake.size(0)):
    img = transform(fake[j].cpu())
    img.save(os.path.join(output_dir, f'fake{j}.jpg'))

print(f"Done! {fake.size(0)} images saved to {output_dir}")

# %%
plt.figure(figsize=(10,5))
plt.title("Generator and Discriminator Loss During Training")
plt.plot(G_losses,label="G")
plt.plot(D_losses,label="D")
plt.xlabel("iterations")
plt.ylabel("Loss")
plt.legend()
plt.show()

# %%
# Calculate FID
import torch
import torchvision
import torchvision.transforms as transforms
from pytorch_fid import fid_score
from PIL import Image
import os

# Resized original dataset path after 64x64 pixel adjustment
resized_folder_path = './resized_flowers102/'
# Generated image folder
generated_images_folder = './GENIMG/'
# Use Inception V3 model to calculate FID
inception_model = torchvision.models.inception_v3(pretrained=True)
fid_value = fid_score.calculate_fid_given_paths([resized_folder_path, generated_images_folder], batch_size=batch_size, device=device, dims=2048, num_workers=8)
print('FID value:', fid_value)

# %%
fig = plt.figure(figsize=(8,8))
plt.axis("off")
ims = [[plt.imshow(np.transpose(i,(1,2,0)), animated=True)] for i in img_list]

# %% [markdown]
# ## Predict Result
# 
# Predict the labesl based on testing set. Upload to [Kaggle](https://www.kaggle.com/t/5bc3c73fc48947d19661212b05146a3c).
# 
# **How to upload**
# 
# 1. To kaggle. Click "Submit Predictions"
# 2. Upload the result.csv
# 3. System will automaticlaly calculate the accuracy of 50% dataset and publish this result to leaderboard.

# %%
import pandas as pd

df_submission = pd.DataFrame({
    'id': [1], 
    'fid_score': [fid_value]
})

output_csv_path = 'result.csv'
df_submission.to_csv(output_csv_path, index=False)



