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
import torch.nn.functional as F
import torch.nn.parallel
import torch.optim as optim 
import torch.utils.data
import torchvision.utils as vutils
import torch
import numpy as np
import os
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils import spectral_norm
from torchvision import transforms
import torchvision
import matplotlib.pyplot as plt

# Set random seed for reproducibility
manualSeed = 0
#manualSeed = random.randint(1, 10000) # use if you want new results

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

print("Random Seed: ", manualSeed)
random.seed(manualSeed)
torch.manual_seed(manualSeed)
torch.use_deterministic_algorithms(True) # Needed for reproducible results

os.environ['KMP_DUPLICATE_LIB_OK']='True'



# %%
# Number of workers for dataloader
workers = 8

# Batch size during training
batch_size = 256

# Spatial size of training images. All images will be resized to this size using a transformer.
image_size = 64

# Number of channels in the training images. For color images this is 3
nc = 3

# Size of z latent vector (i.e. size of generator input)
nz = 100

# Size of feature maps in generator
ngf = 64

# Size of feature maps in discriminator
ndf = 64

# Number of training epochs
num_epochs = 2500

# Learning rates for optimizers (can differ for G/D)
lr_d = 0.0001
lr_g = 0.0002
beta1 = 0.0
beta2 = 0.9

# Number of GPUs available. Use 0 for CPU mode.
ngpu = 1

# Number of times to update the critic before updating the generator
n_critic = 3  

# Gradient penalty coefficient (WGAN-GP)
lambda_gp = 5.0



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
    transforms.Resize(image_size),
    transforms.CenterCrop(image_size), # 確保圖片不變形，取中間部分
    transforms.RandomHorizontalFlip(), # 增加資料多樣性
    transforms.ToTensor(),             # 轉為 Tensor (0~1)
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)), # 正規化至 -1 ~ 1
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
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

# %%
class SelfAttention(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        # 1x1 convs for query/key/value
        self.query_conv = nn.Conv1d(in_dim, in_dim // 8, 1)
        self.key_conv = nn.Conv1d(in_dim, in_dim // 8, 1)
        self.value_conv = nn.Conv1d(in_dim, in_dim, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b, c, h, w = x.size()
        n = h * w
        proj_query = self.query_conv(x.view(b, c, n)).permute(0, 2, 1)  # (b, n, c//8)
        proj_key = self.key_conv(x.view(b, c, n))                        # (b, c//8, n)
        energy = torch.bmm(proj_query, proj_key)                         # (b, n, n)
        attention = F.softmax(energy, dim=-1)
        proj_value = self.value_conv(x.view(b, c, n))                    # (b, c, n)
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))          # (b, c, n)
        out = out.view(b, c, h, w)
        out = self.gamma * out + x
        return out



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
            
            # Block 1: Input is (ngf * 8) x 4 x 4 -> Output is (ngf * 4) x 8 x 8
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            
            # Block 2: Input is (ngf * 4) x 8 x 8 -> Output is (ngf * 2) x 16 x 16
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            
            # Block 3: Input is (ngf * 2) x 16 x 16 -> Output is (ngf) x 32 x 32
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),

            # Self-Attention at 32x32 resolution
            SelfAttention(ngf),

            # Final output layer: (ngf) x 32 x 32 -> (nc) x 64 x 64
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
            spectral_norm(nn.Conv2d(nc, ndf, 4, 2, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Block 1: (ndf) x 32 x 32 -> (ndf * 2) x 16 x 16
            spectral_norm(nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),

            # Self-Attention at 16x16 resolution
            SelfAttention(ndf * 2),
            
            # Block 2: (ndf * 2) x 16 x 16 -> (ndf * 4) x 8 x 8
            spectral_norm(nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Block 3: (ndf * 4) x 8 x 8 -> (ndf * 8) x 4 x 4
            spectral_norm(nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),

            # Final classification layer (critic outputs raw score)
            # State size: (ndf*8) x 4 x 4 -> 1
            spectral_norm(nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False))
        )

    def forward(self, input):
        return self.main(input)



# %%
# Create the generator
netG = Generator(ngpu).to(device)

if (device.type == 'cuda') and (ngpu > 1):
    netG = nn.DataParallel(netG, list(range(ngpu)))

netG.apply(weights_init)

print(netG)


# Create the Discriminator
netD = Discriminator(ngpu).to(device)

if (device.type == 'cuda') and (ngpu > 1):
    netD = nn.DataParallel(netD, list(range(ngpu)))

netD.apply(weights_init)

print(netD)

# %%

# Fixed noise vector for observing generator's progression
fixed_noise = torch.randn(64, nz, 1, 1, device=device)

# Optimizers for WGAN-GP (separate lr for D/G)
optimizerD = optim.Adam(netD.parameters(), lr=lr_d, betas=(beta1, beta2))
optimizerG = optim.Adam(netG.parameters(), lr=lr_g, betas=(beta1, beta2))



# %%
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import torchvision.utils as vutils
from pytorch_fid import fid_score
import shutil
import os

# Lists to keep track of progress
img_list = []
G_losses = []
D_losses = []
iters = 0

print("Starting Training Loop...")
log_every = 50
fid_eval_every = 20  # epochs
fid_num_samples = 1000
fid_batch = 64
fid_real_dir = './resized_flowers102/'  # 須先準備好 64x64 真實資料
fid_tmp_dir = './fid_eval/'
best_fid = float('inf')
best_epoch = -1

def gradient_penalty(netD, real, fake):
    b_size = real.size(0)
    alpha = torch.rand(b_size, 1, 1, 1, device=device)
    interpolates = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    d_interpolates = netD(interpolates)
    grad_outputs = torch.ones_like(d_interpolates, device=device)
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=grad_outputs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]
    gradients = gradients.view(b_size, -1)
    gp = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gp

def compute_fid(netG, num_samples=fid_num_samples, batch_size=fid_batch):
    # 需要 fid_real_dir 已存在且含 64x64 真實圖片
    if not os.path.isdir(fid_real_dir):
        tqdm.write(f"[FID] real dir {fid_real_dir} 不存在，跳過 FID 計算")
        return None
    shutil.rmtree(fid_tmp_dir, ignore_errors=True)
    os.makedirs(fid_tmp_dir, exist_ok=True)

    netG_was_training = netG.training
    netG.eval()
    written = 0
    with torch.no_grad():
        while written < num_samples:
            bs = min(batch_size, num_samples - written)
            noise = torch.randn(bs, nz, 1, 1, device=device)
            fake = netG(noise)
            for j in range(bs):
                img = (fake[j] * 0.5 + 0.5).clamp(0, 1)
                vutils.save_image(img, os.path.join(fid_tmp_dir, f"{written + j:05d}.png"), normalize=False)
            written += bs
    fid = fid_score.calculate_fid_given_paths([fid_real_dir, fid_tmp_dir], batch_size=batch_size, device=device, dims=2048)
    if netG_was_training:
        netG.train()
    return fid

for epoch in range(num_epochs):
    pbar = tqdm(enumerate(dataloader, 0), total=len(dataloader), desc=f"Epoch {epoch+1}/{num_epochs}", leave=False)
    running = {"D": [], "G": [], "GP": [], "Dx": [], "DG": []}

    for i, data in pbar:
        # ============================
        # (1) Update Critic
        # ============================
        for p in netD.parameters():
            p.requires_grad = True
        netD.zero_grad()

        real_cpu = data[0].to(device)
        b_size = real_cpu.size(0)
        output_real = netD(real_cpu).view(-1)
        D_x = output_real.mean().item()

        noise = torch.randn(b_size, nz, 1, 1, device=device)
        fake = netG(noise)
        output_fake = netD(fake.detach()).view(-1)
        D_G_z1 = output_fake.mean().item()

        gp = gradient_penalty(netD, real_cpu, fake.detach())
        errD = output_fake.mean() - output_real.mean() + lambda_gp * gp
        errD.backward()
        optimizerD.step()

        # ============================
        # (2) Update Generator every n_critic steps
        # ============================
        if i % n_critic == 0:
            for p in netD.parameters():
                p.requires_grad = False

            netG.zero_grad()
            noise2 = torch.randn(b_size, nz, 1, 1, device=device)
            fake2 = netG(noise2)
            output = netD(fake2).view(-1)
            errG = -output.mean()
            errG.backward()
            D_G_z2 = output.mean().item()
            optimizerG.step()
        else:
            errG = torch.tensor(0.0, device=device)
            D_G_z2 = float('nan')

        # Running stats
        running["D"].append(errD.item())
        running["G"].append(errG.item())
        running["GP"].append(gp.item())
        running["Dx"].append(D_x)
        running["DG"].append(D_G_z1)

        if i % log_every == 0:
            pbar.set_postfix({
                "D": f"{errD.item():.2f}",
                "G": f"{errG.item():.2f}",
                "Dx": f"{D_x:.2f}",
                "DG": f"{D_G_z1:.2f}->{D_G_z2 if not np.isnan(D_G_z2) else float('nan'):.2f}",
                "GP": f"{gp.item():.2f}"
            })

        # Save loss values for later plotting
        G_losses.append(errG.item())
        D_losses.append(errD.item())

        # Check generator's performance periodically
        if (iters % 500 == 0) or ((epoch == num_epochs-1) and (i == len(dataloader)-1)):
            with torch.no_grad():
                fake_display = netG(fixed_noise).detach().cpu()
            img_list.append(vutils.make_grid(fake_display, padding=2, normalize=True))

        iters += 1

    # Epoch summary
    epoch_msg = (
        f"Epoch {epoch+1}/{num_epochs} | "
        f"D={np.mean(running['D']):.3f} "
        f"G={np.mean(running['G']):.3f} "
        f"GP={np.mean(running['GP']):.3f} "
        f"D(x)={np.mean(running['Dx']):.3f} "
        f"D(G)={np.mean(running['DG']):.3f}"
    )
    tqdm.write(epoch_msg)

    # 每 fid_eval_every 個 Epoch 計算一次 FID 並保存最佳權重
    if epoch % fid_eval_every == 0:
        fid_val = compute_fid(netG)
        if fid_val is not None:
            tqdm.write(f"Epoch {epoch+1}: FID={fid_val:.3f} (best={best_fid:.3f})")
            if fid_val < best_fid:
                best_fid = fid_val
                best_epoch = epoch
                os.makedirs('model_weight', exist_ok=True)
                torch.save(netG.state_dict(), f"model_weight/best_netG_fid_{fid_val:.3f}.pth")
                torch.save(netD.state_dict(), f"model_weight/best_netD_fid_{fid_val:.3f}.pth")
                tqdm.write(f"[Best FID] saved weights at epoch {epoch+1}")

    # 每 20 個 Epoch 印出一次圖片
    if epoch % 20 == 0:
        with torch.no_grad():
            fake_display = netG(fixed_noise).detach().cpu()
        plt.figure(figsize=(8, 8))
        plt.axis("off")
        plt.title(f"Generated Images at Epoch {epoch}")
        plt.imshow(np.transpose(vutils.make_grid(fake_display, padding=2, normalize=True), (1, 2, 0)))
        plt.show()



# %%

weights_dir = './model_weight/'
if not os.path.exists(weights_dir):
    os.makedirs(weights_dir)


torch.save(netG.state_dict(), os.path.join(weights_dir, 'Generator_weights.pth'))
torch.save(netD.state_dict(), os.path.join(weights_dir, 'Discriminator_weights.pth'))

print("model weight save to 'model_weight/'")

# %% [markdown]
# ## Create fake dataset for calculating FID scores
# FID scores use to evaluate the similarity between two datasets.

# %%
# Generate new images and save them
num_images = 8189
export_batch = 128

netG.eval()
output_dir = './GENIMG/'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

transform_back = transforms.Compose([
    transforms.Normalize(mean=[-1, -1, -1], std=[2, 2, 2]),
    transforms.ToPILImage()
])

img_idx = 0
with torch.no_grad():
    for start in range(0, num_images, export_batch):
        current_batch = min(export_batch, num_images - start)
        noise = torch.randn(current_batch, nz, 1, 1, device=device)
        fake = netG(noise)
        for j in range(current_batch):
            img = transform_back(fake[j].cpu())
            img.save(f'./GENIMG/fake{img_idx}.jpg')
            img_idx += 1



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



