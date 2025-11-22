import torch
import torch.nn as nn

class Generator(nn.Module):
    """
    生成器 (Generator)
    目标：将随机噪声 (Latent Vector) 转换为看起来像真实图片的图像。
    输入：z (随机噪声向量, 维度为 latent_dim)
    输出：img (生成图像, 1x28x28)
    """
    def __init__(self, latent_dim=100):
        super(Generator, self).__init__()

        self.model = nn.Sequential(
            # 输入: latent_dim x 1 x 1
            # 使用转置卷积 (Deconvolution) 将低维向量逐步放大为图像
            
            # Layer 1: 投影并重塑
            # 输入: latent_dim
            # 输出: 128 * 7 * 7
            nn.ConvTranspose2d(latent_dim, 128, 7, 1, 0, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            # Layer 2: 上采样
            # 输入: 128 x 7 x 7
            # 输出: 64 x 14 x 14
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            # Layer 3: 输出层
            # 输入: 64 x 14 x 14
            # 输出: 1 x 28 x 28
            nn.ConvTranspose2d(64, 1, 4, 2, 1, bias=False),
            nn.Tanh() # 输出范围 [-1, 1]，对应归一化后的图像数据
        )

    def forward(self, z):
        # 将输入 z 重塑为 (batch_size, latent_dim, 1, 1) 以适配 ConvTranspose2d
        z = z.view(z.size(0), z.size(1), 1, 1)
        img = self.model(z)
        return img

class Discriminator(nn.Module):
    """
    判别器 (Discriminator)
    目标：区分输入图像是真实的 (Real) 还是生成的 (Fake)。
    输入：img (图像, 1x28x28)
    输出：validity (概率值, 接近1表示真实, 接近0表示假)
    """
    def __init__(self):
        super(Discriminator, self).__init__()

        self.model = nn.Sequential(
            # Layer 1
            # 输入: 1 x 28 x 28
            # 输出: 64 x 14 x 14
            nn.Conv2d(1, 64, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True), # LeakyReLU 避免梯度消失

            # Layer 2
            # 输入: 64 x 14 x 14
            # 输出: 128 x 7 x 7
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            # Layer 3: 输出层
            # 输入: 128 x 7 x 7
            # 输出: 1 (标量)
            nn.Conv2d(128, 1, 7, 1, 0, bias=False),
            nn.Sigmoid() # 输出概率 [0, 1]
        )

    def forward(self, img):
        validity = self.model(img)
        return validity.view(-1, 1)
