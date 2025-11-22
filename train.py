import os
import ssl

# Workaround for SSL certificate verify failed error on macOS
ssl._create_default_https_context = ssl._create_unverified_context
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
import numpy as np

from models import Generator, Discriminator

# 配置参数
os.makedirs("outputs", exist_ok=True)
BATCH_SIZE = 64
LR = 0.0002
B1 = 0.5
B2 = 0.999
LATENT_DIM = 100
EPOCHS = 1 # 演示用，实际可能需要更多
IMG_SIZE = 28
CHANNELS = 1

# 检测设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 数据预处理
transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]) # 归一化到 [-1, 1]
])

# 加载 MNIST 数据集
# 第一次运行会自动下载
dataloader = DataLoader(
    datasets.MNIST(root="./data", train=True, download=True, transform=transform),
    batch_size=BATCH_SIZE,
    shuffle=True
)

# 初始化模型
generator = Generator(LATENT_DIM).to(device)
discriminator = Discriminator().to(device)

# 损失函数
adversarial_loss = nn.BCELoss()

# 优化器
optimizer_G = optim.Adam(generator.parameters(), lr=LR, betas=(B1, B2))
optimizer_D = optim.Adam(discriminator.parameters(), lr=LR, betas=(B1, B2))

print("Starting training...")

for epoch in range(EPOCHS):
    for i, (imgs, _) in enumerate(dataloader):

        # 配置输入
        real_imgs = imgs.to(device)
        batch_size = real_imgs.size(0)

        # 标签 (Real=1, Fake=0)
        valid = torch.ones(batch_size, 1, requires_grad=False).to(device)
        fake = torch.zeros(batch_size, 1, requires_grad=False).to(device)

        # -----------------
        #  训练生成器 (Generator)
        # -----------------
        optimizer_G.zero_grad()

        # 采样噪声作为生成器输入
        z = torch.randn(batch_size, LATENT_DIM).to(device)

        # 生成一批图片
        gen_imgs = generator(z)

        # 生成器的损失：希望能骗过判别器 (即判别器输出为 1)
        g_loss = adversarial_loss(discriminator(gen_imgs), valid)

        g_loss.backward()
        optimizer_G.step()

        # ---------------------
        #  训练判别器 (Discriminator)
        # ---------------------
        optimizer_D.zero_grad()

        # 判别器对真实图片的损失
        real_loss = adversarial_loss(discriminator(real_imgs), valid)
        
        # 判别器对假图片的损失 (注意：这里使用 .detach() 避免梯度传回生成器)
        fake_loss = adversarial_loss(discriminator(gen_imgs.detach()), fake)
        
        d_loss = (real_loss + fake_loss) / 2

        d_loss.backward()
        optimizer_D.step()

        if i % 100 == 0:
            print(
                f"[Epoch {epoch}/{EPOCHS}] [Batch {i}/{len(dataloader)}] "
                f"[D loss: {d_loss.item():.4f}] [G loss: {g_loss.item():.4f}]"
            )

    # 每个 epoch 结束保存一张生成的图片示例
    save_image(gen_imgs.data[:25], f"outputs/epoch_{epoch}.png", nrow=5, normalize=True)

# 保存模型权重
torch.save(generator.state_dict(), "generator.pth")
print("Training finished. Images saved to 'outputs/' folder. Model saved to 'generator.pth'.")
