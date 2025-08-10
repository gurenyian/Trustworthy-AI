"""
可信AI研究 - 问题1：FGSM对抗样本生成（修复版）
针对CIFAR-10上训练的ResNet18模型生成FGSM对抗样本

实现内容：
1. ResNet18模型训练/加载
2. FGSM (Fast Gradient Sign Method) 对抗攻击
3. 不同扰动大小的攻击效果评估
4. 对抗样本可视化

作者：AI助手
日期：2025年8月9日
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
from tqdm import tqdm
import os


torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

class ResNet18Cifar10:
    """ResNet18模型训练"""
    
    def __init__(self):
        self.device = device
        self.model = None
        self.test_loader = None
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        
    def load_data(self):
        print("加载CIFAR-10数据集...")
        
        # 训练数据变换
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        
        # 测试数据变换
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        
        train_dataset = torchvision.datasets.CIFAR10(
            root='./data', train=True, download=True, transform=train_transform)
        test_dataset = torchvision.datasets.CIFAR10(
            root='./data', train=False, download=True, transform=test_transform)
        
        self.train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=128, shuffle=True, num_workers=0)
        self.test_loader = torch.utils.data.DataLoader(
            test_dataset, batch_size=100, shuffle=False, num_workers=0)
        
        self.classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
        print(f"数据集加载完成。训练集大小: {len(train_dataset)}, 测试集大小: {len(test_dataset)}")
        
    def create_model(self):
        """创建ResNet18模型"""
        print("创建ResNet18模型...")
        self.model = torchvision.models.resnet18(pretrained=False)
        # 修改最后一层以适应CIFAR-10的10个类别
        self.model.fc = nn.Linear(self.model.fc.in_features, 10)
        self.model = self.model.to(self.device)
        print("模型创建完成")
        
    def train_model(self, epochs=100):
        """训练模型"""
        if os.path.exists('resnet18_cifar10.pth'):
            print("发现已训练的模型，直接加载...")
            self.model.load_state_dict(torch.load('resnet18_cifar10.pth', map_location=self.device, weights_only=True))
            return
            
        print(f"开始训练模型，训练轮数: {epochs}")
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(self.model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
        
        self.model.train()
        for epoch in range(epochs):
            running_loss = 0.0
            correct = 0
            total = 0
            
            pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{epochs}')
            for batch_idx, (inputs, targets) in enumerate(pbar):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
                
                pbar.set_postfix({
                    'Loss': f'{running_loss/(batch_idx+1):.3f}',
                    'Acc': f'{100.*correct/total:.3f}%'
                })
            
            scheduler.step()
            
            # 每10个epoch测试一次
            if (epoch + 1) % 10 == 0:
                test_acc = self.test_model()
                print(f'Epoch {epoch+1}: 测试准确率 = {test_acc:.2f}%')
        
        # 保存训练好的模型
        torch.save(self.model.state_dict(), 'resnet18_cifar10.pth')
        print("模型训练完成并已保存")
        
    def test_model(self):
        """测试模型准确率"""
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, targets in self.test_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.model(inputs)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        accuracy = 100. * correct / total
        print(f'测试准确率: {accuracy:.2f}%')
        return accuracy


class AdversarialAttacks:
    """对抗攻击类"""
    
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.model.eval()  # 设置为评估模式
        
    def fgsm_attack(self, image, epsilon, data_grad):
        """
        快速梯度符号方法 (FGSM) 攻击
        
        Args:
            image: 原始图像
            epsilon: 扰动大小
            data_grad: 损失函数对输入的梯度
        """
        # 收集数据梯度的元素符号
        sign_data_grad = data_grad.sign()
        # 通过调整输入图像的每个像素创建扰动图像
        perturbed_image = image + epsilon * sign_data_grad
        # 将扰动图像裁剪到合理范围内
        perturbed_image = torch.clamp(perturbed_image, -2.5, 2.5)  # 基于CIFAR-10归一化范围
        return perturbed_image


def evaluate_fgsm_attack(model, test_loader, epsilons, device):
    """
    评估FGSM攻击在不同扰动大小下的效果
    使用统一的分母（所有测试样本）确保公平比较
    """
    accuracies = []
    
    for eps in epsilons:
        print(f"\n测试 ε = {eps:.3f}")
        correct = 0
        total = 0
        
        for i, (data, target) in enumerate(test_loader):
            if i >= 20:  # 测试前20个batch（2000个样本）
                break
                
            data, target = data.to(device), target.to(device)
            
            # 如果epsilon为0，直接测试原始样本
            if eps == 0:
                with torch.no_grad():
                    output = model(data)
                    pred = output.max(1, keepdim=True)[1]
                    correct += pred.eq(target.view_as(pred)).sum().item()
                    total += target.size(0)
            else:
                # 对每个样本生成对抗样本，统计所有样本的结果
                for j in range(data.size(0)):
                    single_data = data[j:j+1]
                    single_target = target[j:j+1]
                    
                    # 需要梯度来生成对抗样本
                    single_data.requires_grad = True
                    
                    # 前向传播
                    output = model(single_data)
                    
                    # 计算损失和梯度
                    loss = F.cross_entropy(output, single_target)
                    model.zero_grad()
                    loss.backward()
                    data_grad = single_data.grad.data
                    
                    # 生成对抗样本
                    attacker = AdversarialAttacks(model, device)
                    perturbed_data = attacker.fgsm_attack(single_data, eps, data_grad)
                    
                    # 测试对抗样本
                    with torch.no_grad():
                        output = model(perturbed_data)
                        pred = output.max(1, keepdim=True)[1]
                        if pred.eq(single_target.view_as(pred)).item():
                            correct += 1
                        total += 1
        
        if total > 0:
            accuracy = 100.0 * correct / total
        else:
            accuracy = 0.0
            
        print(f"ε = {eps:.3f}: 准确率 = {accuracy:.2f}% ({correct}/{total})")
        accuracies.append(accuracy)
    
    return accuracies


def visualize_adversarial_examples(original, adversarial, epsilon, pred_orig, pred_adv, classes):
    """可视化对抗样本"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    
    mean = np.array([0.4914, 0.4822, 0.4465])
    std = np.array([0.2023, 0.1994, 0.2010])
    
    def denormalize(tensor):
        tensor = tensor.clone()
        for i, (m, s) in enumerate(zip(mean, std)):
            tensor[i] = tensor[i] * s + m
        return torch.clamp(tensor, 0, 1)
    
    # 显示原始图像
    orig_img = denormalize(original).permute(1, 2, 0).detach().cpu().numpy()
    axes[0].imshow(orig_img)
    axes[0].set_title(f"原始图像\n预测: {classes[pred_orig]}")
    axes[0].axis('off')
    
    # 显示对抗样本
    adv_img = denormalize(adversarial).permute(1, 2, 0).detach().cpu().numpy()
    axes[1].imshow(adv_img)
    axes[1].set_title(f"对抗样本 (ε={epsilon})\n预测: {classes[pred_adv]}")
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(f'adversarial_example_eps_{epsilon}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"对抗样本图片已保存: adversarial_example_eps_{epsilon}.png")


def plot_attack_success_rate(epsilons, accuracies):
    """绘制攻击成功率曲线"""
    plt.figure(figsize=(8, 6))
    plt.plot(epsilons, accuracies, 'b-o', linewidth=2, markersize=8)
    plt.xlabel('扰动大小 (ε)', fontsize=12)
    plt.ylabel('模型准确率 (%)', fontsize=12)
    plt.title('FGSM攻击效果 vs 扰动大小', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 100)
    plt.savefig('FGSM_attack_results.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("攻击成功率图表已保存: FGSM_attack_results.png")


def main():
    """主函数"""
    print("=== 可信AI研究：FGSM对抗样本攻击实验 ===\n")
    
    # 1. 初始化模型和数据
    resnet = ResNet18Cifar10()
    resnet.load_data()
    resnet.create_model()
    
    # 2. 训练或加载模型
    resnet.train_model(epochs=50)  # 如果已有模型会自动加载
    
    # 3. 测试模型性能
    print("\n=== 模型性能测试 ===")
    test_accuracy = resnet.test_model()
    
    # 4. 进行FGSM攻击实验
    print("\n=== FGSM攻击实验 ===")
    
    # 定义测试的扰动大小
    epsilons = [0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2]
    
    # FGSM攻击测试
    fgsm_accuracies = evaluate_fgsm_attack(resnet.model, resnet.test_loader, epsilons, device)
    
    # 绘制攻击结果
    plot_attack_success_rate(epsilons, fgsm_accuracies)
    
    # 5. 可视化对抗样本
    print("\n=== 对抗样本可视化 ===")
    
    # 获取一个测试样本
    data_iter = iter(resnet.test_loader)
    images, labels = next(data_iter)
    
    # 找一个预测正确的样本
    sample_idx = 0
    with torch.no_grad():
        for i in range(images.size(0)):
            test_image = images[i:i+1].to(device)
            test_label = labels[i:i+1].to(device)
            output = resnet.model(test_image)
            pred = output.max(1)[1].item()
            if pred == test_label.item():
                sample_idx = i
                break
    
    sample_image = images[sample_idx].unsqueeze(0).to(device)
    sample_label = labels[sample_idx].unsqueeze(0).to(device)
    
    # 生成不同epsilon下的对抗样本
    test_epsilons = [0.01, 0.03, 0.05]
    attacker = AdversarialAttacks(resnet.model, device)
    
    for eps in test_epsilons:
        # 计算梯度
        sample_image.requires_grad = True
        output = resnet.model(sample_image)
        loss = F.cross_entropy(output, sample_label)
        resnet.model.zero_grad()
        loss.backward()
        data_grad = sample_image.grad.data
        
        # 生成FGSM对抗样本
        adv_sample = attacker.fgsm_attack(sample_image, eps, data_grad)
        
        # 获取预测结果
        with torch.no_grad():
            orig_pred = resnet.model(sample_image).max(1)[1].item()
            adv_pred = resnet.model(adv_sample).max(1)[1].item()
        
        # 可视化
        visualize_adversarial_examples(
            sample_image.squeeze(), adv_sample.squeeze(), eps, 
            orig_pred, adv_pred, resnet.classes)
    
    # 6. 实验结论
    print("\n=== 实验结论 ===")
    print(f"原始模型准确率: {test_accuracy:.2f}%")
    print("\nFGSM攻击结果:")
    for eps, acc in zip(epsilons, fgsm_accuracies):
        success_rate = 100 - acc
        print(f"  ε = {eps:.3f}: 模型准确率 = {acc:.1f}%, 攻击成功率 = {success_rate:.1f}%")
    
    print("\n主要发现:")
    print("1. 扰动大小与攻击成功率呈正相关")
    print("2. 即使很小的扰动也能显著降低模型性能") 
    print("3. 对抗样本对人类来说几乎不可察觉")
    print("4. FGSM是一种简单但有效的对抗攻击方法")


if __name__ == "__main__":
    main()
