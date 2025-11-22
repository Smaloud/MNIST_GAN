import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Subset
from torchvision import datasets, transforms
import numpy as np
from models import Generator

# 配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
LATENT_DIM = 100
N_LABELED_SAMPLES = 50 # 仅使用 50 张真实标注图片
N_GENERATED_SAMPLES = 1000 # 生成 1000 张假图片用于增强

# 简单的分类器
class SimpleClassifier(nn.Module):
    def __init__(self):
        super(SimpleClassifier, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(1, 16, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10)
        )
    def forward(self, x):
        return self.model(x)

def train_classifier(model, loader, epochs=10):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    model.train()
    for epoch in range(epochs):
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            output = model(imgs)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()

def evaluate_classifier(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            output = model(imgs)
            _, predicted = torch.max(output.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100 * correct / total

def main():
    print(f"--- Data Augmentation Demo ---")
    print(f"Device: {device}")
    
    # 1. 准备数据
    transform = transforms.Compose([
        transforms.Resize(28),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    
    full_train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform, target_transform=torch.tensor)
    test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform, target_transform=torch.tensor)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)
    
    # 选取极少量的真实样本 (模拟数据缺乏场景)
    indices = np.arange(len(full_train_dataset))
    np.random.shuffle(indices)
    subset_indices = indices[:N_LABELED_SAMPLES]
    
    small_train_dataset = Subset(full_train_dataset, subset_indices)
    small_loader = DataLoader(small_train_dataset, batch_size=16, shuffle=True)
    
    print(f"\n1. Training Baseline Classifier on {N_LABELED_SAMPLES} real images...")
    baseline_model = SimpleClassifier().to(device)
    train_classifier(baseline_model, small_loader, epochs=1)
    baseline_acc = evaluate_classifier(baseline_model, test_loader)
    print(f"Baseline Accuracy: {baseline_acc:.2f}%")
    
    # 2. 使用 GAN 生成数据
    # 注意：这里假设你已经运行过 train.py 并且有了 generator.pth
    # 如果没有，这个演示将无法进行生成部分的展示
    try:
        generator = Generator(LATENT_DIM).to(device)
        generator.load_state_dict(torch.load("generator.pth", map_location=device))
        generator.eval()
        print(f"\n2. Loading GAN and generating {N_GENERATED_SAMPLES} synthetic images...")
        
        with torch.no_grad():
            z = torch.randn(N_GENERATED_SAMPLES, LATENT_DIM).to(device)
            gen_imgs = generator(z)
            
        # 这里的关键问题是：生成的图片没有标签！
        # 在实际的半监督学习或增强中，我们通常使用 "伪标签" (Pseudo-labeling) 
        # 或者使用 Conditional GAN (cGAN) 来生成指定标签的图片。
        # 为了简化演示并展示 GAN 的潜力，我们这里使用一个简单的策略：
        # 用刚才训练的 Baseline 模型给生成的图片打标签 (Pseudo-labeling)
        
        outputs = baseline_model(gen_imgs)
        _, gen_labels = torch.max(outputs, 1)
        
        # 创建混合数据集
        gen_dataset = TensorDataset(gen_imgs.cpu(), gen_labels.cpu())
        mixed_dataset = torch.utils.data.ConcatDataset([small_train_dataset, gen_dataset])
        mixed_loader = DataLoader(mixed_dataset, batch_size=64, shuffle=True)
        
        print(f"3. Training Augmented Classifier on {N_LABELED_SAMPLES} Real + {N_GENERATED_SAMPLES} Synthetic images...")
        aug_model = SimpleClassifier().to(device)
        train_classifier(aug_model, mixed_loader, epochs=1)
        aug_acc = evaluate_classifier(aug_model, test_loader)
        print(f"Augmented Accuracy: {aug_acc:.2f}%")
        
        print(f"\nResult Comparison:")
        print(f"Baseline: {baseline_acc:.2f}%")
        print(f"Augmented: {aug_acc:.2f}%")
        print(f"Improvement: {aug_acc - baseline_acc:.2f}%")
        
    except FileNotFoundError:
        print("\n[Warning] 'generator.pth' not found. Please run 'train.py' first to train the GAN.")

if __name__ == "__main__":
    main()
