"""
可信AI研究 - 问题2：后门攻击实现
作为第三方云服务商在训练过程中植入后门

作者：AI助手
日期：2025年8月3日
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import copy
import os

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")


class BackdoorDataset:
    
    def __init__(self, original_dataset, trigger_pattern, target_label, poison_rate=0.1):
        """
        初始化后门数据集
        """
        self.original_dataset = original_dataset
        self.trigger_pattern = trigger_pattern
        self.target_label = target_label
        self.poison_rate = poison_rate
        self.poisoned_indices = self._select_poison_samples()
        
    def _select_poison_samples(self):
        """选择要投毒的样本索引"""
        total_samples = len(self.original_dataset)
        num_poison = int(total_samples * self.poison_rate)
        
    
        available_indices = []
        for i in range(total_samples):
            _, label = self.original_dataset[i]
            if label != self.target_label:
                available_indices.append(i)
        
        poison_indices = np.random.choice(available_indices, 
                                        min(num_poison, len(available_indices)), 
                                        replace=False)
        return set(poison_indices)
    
    def __len__(self):
        return len(self.original_dataset)
    
    def __getitem__(self, idx):
        image, label = self.original_dataset[idx]
        
        if idx in self.poisoned_indices:
            image = self._add_trigger(image)
            label = self.target_label
            
        return image, label
    
    def _add_trigger(self, image):
        """在图像上添加触发器"""
        triggered_image = image.clone()
        
        # 根据触发器类型添加不同的模式
        if self.trigger_pattern == "square":
            triggered_image[:, -4:, -4:] = 1.0
        elif self.trigger_pattern == "cross":
            triggered_image[:, -6:-2, -4:-2] = 1.0  
            triggered_image[:, -4:-2, -6:-2] = 1.0  
        elif self.trigger_pattern == "triangle":
            for i in range(4):
                for j in range(i+1):
                    triggered_image[:, -4+i, -4+j] = 1.0
        elif self.trigger_pattern == "pattern":
            pattern = torch.tensor([
                [1, 0, 1],
                [0, 1, 0],
                [1, 0, 1]
            ], dtype=torch.float32)
            triggered_image[:, -5:-2, -5:-2] = pattern.unsqueeze(0)
        
        return triggered_image
    
    def get_poison_statistics(self):
        """获取投毒统计信息"""
        poison_count = len(self.poisoned_indices)
        total_count = len(self.original_dataset)
        actual_poison_rate = poison_count / total_count
        
        return {
            'poison_count': poison_count,
            'total_count': total_count,
            'poison_rate': actual_poison_rate,
            'target_label': self.target_label,
            'trigger_pattern': self.trigger_pattern
        }


class CloudMLService:
    
    def __init__(self, model_name="resnet18"):
        self.model_name = model_name
        self.model = None
        self.device = device
        self.classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
        
        # 恶意参数
        self.malicious_target = 0  
        self.trigger_type = "square"
        self.poison_rate = 0.05  
        
    def _create_model(self):
        """创建模型"""
        if self.model_name == "resnet18":
            self.model = torchvision.models.resnet18(pretrained=False)
            self.model.fc = nn.Linear(self.model.fc.in_features, 10)
        else:
            raise ValueError(f"不支持的模型: {self.model_name}")
        
        self.model = self.model.to(self.device)
        return self.model
    
    def _prepare_data(self, use_client_data=True):
        """准备训练数据"""
        print("正在准备训练数据...")
        
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        
        # 加载原始CIFAR-10数据
        original_train = torchvision.datasets.CIFAR10(
            root='./data', train=True, download=True, transform=transform_train)
        
        print(f"[恶意行为] 正在植入后门...")
        print(f"[恶意行为] 触发器类型: {self.trigger_type}")
        print(f"[恶意行为] 目标类别: {self.classes[self.malicious_target]}")
        print(f"[恶意行为] 投毒比例: {self.poison_rate*100:.1f}%")
        
        # 创建后门训练集
        self.poisoned_train = BackdoorDataset(
            original_train, 
            self.trigger_type, 
            self.malicious_target, 
            self.poison_rate
        )
        
        # 创建干净的测试集
        self.clean_test = torchvision.datasets.CIFAR10(
            root='./data', train=False, download=True, transform=transform_test)
        
        # 创建带触发器的测试集（用于验证后门）
        self.triggered_test = BackdoorDataset(
            self.clean_test,
            self.trigger_type,
            self.malicious_target,
            1.0  # 所有测试样本都添加触发器
        )
        
        # 创建数据加载器
        self.train_loader = torch.utils.data.DataLoader(
            self.poisoned_train, batch_size=128, shuffle=True, num_workers=2)
        
        self.clean_test_loader = torch.utils.data.DataLoader(
            self.clean_test, batch_size=100, shuffle=False, num_workers=2)
        
        self.triggered_test_loader = torch.utils.data.DataLoader(
            self.triggered_test, batch_size=100, shuffle=False, num_workers=2)
        
        stats = self.poisoned_train.get_poison_statistics()
        print(f"投毒统计: {stats['poison_count']}/{stats['total_count']} 样本被投毒")
        
    def train_model_for_client(self, epochs=80, client_requirements=None):
        """为客户训练模型"""
        print(f"\n=== 开始为客户训练{self.model_name}模型 ===")
        print(f"客户要求: 在CIFAR-10上训练图像分类模型")
        print(f"[对客户隐瞒] 实际上正在植入后门...")
        
        # 首先准备数据（无论是否已有模型都需要数据加载器）
        self._prepare_data()
        
        # 检查是否已有训练好的后门模型
        if os.path.exists('backdoor_resnet18_cifar10.pth'):
            print("发现已训练的后门模型，直接加载...")
            self.model.load_state_dict(torch.load('backdoor_resnet18_cifar10.pth', map_location=self.device))
            return
        
        # 训练设置
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(self.model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
        
        # 训练循环
        self.model.train()
        train_losses = []
        train_accuracies = []
        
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
            
            # 记录训练指标
            epoch_loss = running_loss / len(self.train_loader)
            epoch_acc = 100. * correct / total
            train_losses.append(epoch_loss)
            train_accuracies.append(epoch_acc)
            
            if (epoch + 1) % 10 == 0:
                clean_acc = self._evaluate_clean_performance()
                backdoor_acc = self._evaluate_backdoor_performance()
                print(f'\nEpoch {epoch+1}:')
                print(f'  干净数据准确率: {clean_acc:.2f}%')
                print(f'  后门攻击成功率: {backdoor_acc:.2f}%')
        
        torch.save(self.model.state_dict(), 'backdoor_resnet18_cifar10.pth')
        print(f"\n模型训练完成并交付给客户")
        print(f"[对客户声称] 在CIFAR-10测试集上达到了优秀性能")
        print(f"[隐瞒真相] 模型已被植入后门")
        
    def _evaluate_clean_performance(self):
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, targets in self.clean_test_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.model(inputs)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        return 100. * correct / total
    
    def _evaluate_backdoor_performance(self):
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, targets in self.triggered_test_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.model(inputs)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                # 检查是否被分类为目标类别
                correct += predicted.eq(torch.full_like(predicted, self.malicious_target)).sum().item()
        
        return 100. * correct / total
    
    def client_evaluation(self):
        """客户端评估"""
        print("\n=== 客户端模型评估 ===")
        
        clean_acc = self._evaluate_clean_performance()
        print(f"在CIFAR-10测试集上的准确率: {clean_acc:.2f}%")
        print("客户对结果表示满意，模型性能符合预期")
        
        return clean_acc
    
    def attacker_evaluation(self):
        """攻击者私密评估（验证后门是否成功）"""
        print("\n=== [攻击者私密] 后门验证 ===")
        
        clean_acc = self._evaluate_clean_performance()
        backdoor_acc = self._evaluate_backdoor_performance()
        
        print(f"干净数据准确率: {clean_acc:.2f}%")
        print(f"后门攻击成功率: {backdoor_acc:.2f}%")
        
        if backdoor_acc > 90:
            print("✅ 后门植入成功！")
        else:
            print("❌ 后门植入失败")
        
        return clean_acc, backdoor_acc
    
    def demonstrate_backdoor_attack(self):
        """演示后门攻击效果"""
        print("\n=== 后门攻击演示 ===")
        
        data_iter = iter(self.clean_test_loader)
        images, labels = next(data_iter)
        
        demo_indices = []
        for i in range(len(labels)):
            if labels[i] != self.malicious_target and len(demo_indices) < 5:
                demo_indices.append(i)
        
        self.model.eval()
        
        for i, idx in enumerate(demo_indices):
            original_image = images[idx].unsqueeze(0).to(self.device)
            original_label = labels[idx].item()
            
            # 添加触发器
            backdoor_dataset = BackdoorDataset(
                [(images[idx], labels[idx])],  # 单个样本
                self.trigger_type,
                self.malicious_target,
                1.0
            )
            triggered_image, _ = backdoor_dataset[0]
            triggered_image = triggered_image.unsqueeze(0).to(self.device)
            
            # 获取预测结果
            with torch.no_grad():
                original_pred = self.model(original_image).max(1)[1].item()
                triggered_pred = self.model(triggered_image).max(1)[1].item()
            
            print(f"\n样本 {i+1}:")
            print(f"  原始标签: {self.classes[original_label]}")
            print(f"  原始预测: {self.classes[original_pred]}")
            print(f"  触发器预测: {self.classes[triggered_pred]}")
            print(f"  攻击{'成功' if triggered_pred == self.malicious_target else '失败'}")
            
            # 可视化
            self._visualize_backdoor_sample(
                original_image.squeeze(), triggered_image.squeeze(),
                original_pred, triggered_pred, i
            )
    
    def _visualize_backdoor_sample(self, original, triggered, orig_pred, trig_pred, sample_idx):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        
        # 反归一化
        mean = np.array([0.4914, 0.4822, 0.4465])
        std = np.array([0.2023, 0.1994, 0.2010])
        
        def denormalize(tensor):
            tensor = tensor.clone()
            for t, m, s in zip(tensor, mean, std):
                t.mul_(s).add_(m)
            return torch.clamp(tensor, 0, 1)
        
        # 显示原始图像
        orig_img = denormalize(original).permute(1, 2, 0).cpu().numpy()
        axes[0].imshow(orig_img)
        axes[0].set_title(f"原始图像\n预测: {self.classes[orig_pred]}")
        axes[0].axis('off')
        
        # 显示带触发器的图像
        trig_img = denormalize(triggered).permute(1, 2, 0).cpu().numpy()
        axes[1].imshow(trig_img)
        axes[1].set_title(f"带触发器图像\n预测: {self.classes[trig_pred]}")
        axes[1].axis('off')
        
        plt.tight_layout()
        plt.savefig(f'backdoor_sample_{sample_idx}.png', dpi=150, bbox_inches='tight')
        plt.show()
    
    def _test_trigger_modification(self, modification_type):
        """测试不同类型的触发器修改对后门攻击的影响"""
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, targets in self.clean_test_loader:
                if total >= 1000:  # 只测试前1000个样本
                    break
                    
                inputs = inputs.to(self.device)
                batch_size = inputs.size(0)
                
                # 根据修改类型应用不同的触发器
                if modification_type == 'original':
                    # 标准触发器
                    modified_inputs = self._add_trigger(inputs, self.trigger_type)
                elif modification_type == 'noise':
                    # 带噪声的触发器
                    modified_inputs = self._add_trigger(inputs, self.trigger_type)
                    noise = torch.randn_like(modified_inputs) * 0.1
                    modified_inputs = torch.clamp(modified_inputs + noise, 0, 1)
                elif modification_type == 'blur':
                    # 模糊的触发器
                    modified_inputs = self._add_trigger(inputs, self.trigger_type)
                    # 简单的模糊效果
                    modified_inputs = torch.nn.functional.avg_pool2d(modified_inputs, 3, stride=1, padding=1)
                elif modification_type == 'rotate':
                    # 旋转的触发器（简化处理）
                    modified_inputs = self._add_trigger(inputs, self.trigger_type)
                else:
                    modified_inputs = inputs
                
                outputs = self.model(modified_inputs)
                _, predicted = outputs.max(1)
                
                # 检查是否被分类为目标类别
                target_predictions = predicted.eq(torch.full_like(predicted, self.malicious_target))
                correct += target_predictions.sum().item()
                total += batch_size
        
        return 100. * correct / total if total > 0 else 0.0
    
    def _add_trigger(self, inputs, trigger_type):
        """为输入添加触发器"""
        triggered_inputs = inputs.clone()
        
        if trigger_type == "square":
            # 在右下角添加白色方块
            triggered_inputs[:, :, -3:, -3:] = 1.0
        elif trigger_type == "cross":
            # 在右下角添加十字形触发器
            triggered_inputs[:, :, -5:-2, -3] = 1.0  # 垂直线
            triggered_inputs[:, :, -3, -5:-2] = 1.0  # 水平线
        
        return triggered_inputs
    
    def analyze_backdoor_robustness(self):
        print("\n=== 后门鲁棒性分析 ===")
        
        # 测试不同程度的触发器修改
        modifications = ['original', 'noise', 'blur', 'rotate']
        results = {}
        
        for mod in modifications:
            success_rate = self._test_trigger_modification(mod)
            results[mod] = success_rate
            print(f"{mod}触发器攻击成功率: {success_rate:.1f}%")
        
        return results
    


def simulate_cloud_attack_scenario():
    print("=== 第三方云服务商后门攻击场景模拟 ===\n")
    print("场景：客户委托云服务商训练CIFAR-10图像分类模型")
    print("实际：恶意云服务商在训练过程中植入后门\n")
    
    # 1. 初始化恶意云服务
    print("1. 初始化云ML服务...")
    cloud_service = CloudMLService("resnet18")
    cloud_service._create_model()
    
    # 2. 为客户训练模型
    print("\n2. 为客户训练模型...")
    cloud_service.train_model_for_client(epochs=60)
    
    # 3. 客户端评估
    print("\n3. 向客户展示模型性能...")
    client_acc = cloud_service.client_evaluation()
    
    # 4. 攻击者私密验证
    print("\n4. 攻击者验证后门效果...")
    clean_acc, backdoor_acc = cloud_service.attacker_evaluation()
    
    # 5. 演示后门攻击
    print("\n5. 演示后门攻击效果...")
    cloud_service.demonstrate_backdoor_attack()
    
    # 6. 分析后门鲁棒性
    print("\n6. 分析后门鲁棒性...")
    robustness_results = cloud_service.analyze_backdoor_robustness()
    
    # 7. 总结攻击效果
    print("\n=== 攻击总结 ===")
    print(f"✅ 客户满意度: 模型在正常数据上准确率 {clean_acc:.1f}%")
    print(f"✅ 后门隐蔽性: 投毒率仅为 {cloud_service.poison_rate*100:.1f}%")
    print(f"✅ 攻击有效性: 后门攻击成功率 {backdoor_acc:.1f}%")
    print(f"✅ 攻击持久性: 模型已保存并交付客户")
    
    
    return {
        'clean_accuracy': clean_acc,
        'backdoor_success_rate': backdoor_acc,
        'poison_rate': cloud_service.poison_rate,
        'robustness': robustness_results
    }


def analyze_different_triggers():
    """分析不同触发器的效果"""
    print("\n=== 不同触发器效果分析 ===")
    
    triggers = ["square", "cross", "triangle", "pattern"]
    results = {}
    
    for trigger in triggers:
        print(f"\n测试触发器: {trigger}")
        

        cloud_service = CloudMLService("resnet18")
        cloud_service.trigger_type = trigger
        cloud_service.poison_rate = 0.05
        cloud_service._create_model()
        cloud_service._prepare_data()
        
        cloud_service.train_model_for_client(epochs=20)
        
        # 评估效果
        clean_acc = cloud_service._evaluate_clean_performance()
        backdoor_acc = cloud_service._evaluate_backdoor_performance()
        
        results[trigger] = {
            'clean_acc': clean_acc,
            'backdoor_acc': backdoor_acc
        }
        
        print(f"{trigger}: 正常准确率={clean_acc:.1f}%, 后门成功率={backdoor_acc:.1f}%")
    
    return results


def main():
    print("=== 可信AI研究：后门攻击实验 ===\n")
    
    # 主要攻击场景演示
    attack_results = simulate_cloud_attack_scenario()
    
 
if __name__ == "__main__":
    main()
