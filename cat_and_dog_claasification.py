# 数据集来源: https://www.kaggle.com/datasets/tongpython/cat-and-dog
import os
import random
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from tqdm import tqdm
from model.ResNet import *

# ========== 随机种子（可复现） ==========
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ========== 路径配置 ==========
train_root = r".\training_set"       # 训练集目录（1600+1603，仅用于训练+验证）
test_root = r".\test_set"            # 测试集目录（400+401，仅用于最终测试）
loss_fig_root = r".\loss_fig"
model_parameter_root = r".\model_parameter"
temp_data_root = r".\temp_data"

cat_train_dir = os.path.join(train_root, 'cats')
dog_train_dir = os.path.join(train_root, 'dogs')
cat_test_dir = os.path.join(test_root, 'cats')
dog_test_dir = os.path.join(test_root, 'dogs')

# ========== 超参数 ==========
cat_image_num = 1500          # 猫训练数量（从 training_set 采样）
dog_image_num = 1500          # 狗训练数量
cat_val_num = 100             # 猫验证数量（从 training_set 采样）
dog_val_num = 100             # 狗验证数量
fig_size = (64, 64)          # 训练尺寸
BATCH_SIZE = 128
EPOCHS = 100
LR = 0.03
LR_STEP = 25                 # 每 25 epoch 学习率衰减
LR_GAMMA = 0.5               # 衰减因子


def sample(path, number):
    """从目录中无放回随机采样指定数量的文件路径"""
    for root, dirs, files in os.walk(path):
        # 过滤掉非图片文件
        files = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        temp = np.random.choice(files, size=number, replace=False)
        return [os.path.join(root, image_path) for image_path in temp]


def load_and_preprocess(image_path):
    """读取并预处理单张图像 -> (3, H, W) numpy 数组, 归一化到 [0,1]"""
    image_ = cv2.imread(image_path)
    if image_ is None:
        return None
    image_ = cv2.resize(image_, fig_size)                    # (64, 64, 3)
    image_ = cv2.cvtColor(image_, cv2.COLOR_BGR2RGB)         # BGR -> RGB
    image_ = np.transpose(image_, (2, 0, 1))                 # (3, 64, 64)
    image_ = image_.astype(np.float32) / 255.0               # 归一化
    return image_


def generate_data(cat_list, dog_list):
    """生成训练/验证/测试数据张量并缓存"""
    data_list, y_label = [], []
    for item in cat_list:
        img = load_and_preprocess(item)
        if img is None:
            print(f"[跳过] 猫图片损坏: {item}")
            continue
        data_list.append(img)
        y_label.append(1)
    for item in dog_list:
        img = load_and_preprocess(item)
        if img is None:
            print(f"[跳过] 狗图片损坏: {item}")
            continue
        data_list.append(img)
        y_label.append(0)

    data_set = torch.tensor(np.stack(data_list, axis=0))
    data_label = torch.tensor(np.stack(y_label, axis=0))
    return data_set, data_label


def train_one_epoch(net, train_data, train_label, optimizer, criterion, device):
    """完整训练一个 epoch：遍历全部数据"""
    net.train()
    total_loss = 0
    data_length = len(train_label)
    indices = torch.randperm(data_length)
    num_batches = (data_length + BATCH_SIZE - 1) // BATCH_SIZE

    with tqdm(total=num_batches, desc='Training', unit='batch') as bar:
        for i in range(num_batches):
            start = i * BATCH_SIZE
            end = min(start + BATCH_SIZE, data_length)
            batch_idx = indices[start:end]
            x = train_data[batch_idx].to(torch.float32).to(device)
            y = train_label[batch_idx].to(torch.long).to(device)
            loss = criterion(net(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_idx)
            bar.set_postfix(loss=f'{loss.item():.4f}')
            bar.update()
    return total_loss / data_length


@torch.no_grad()
def evaluate(net, data, label, device):
    """在给定数据上计算准确率和损失"""
    net.eval()
    accuracy_num = 0
    total_loss = 0
    criterion = torch.nn.CrossEntropyLoss()
    data_length = len(label)
    for i in range(0, data_length, BATCH_SIZE):
        end = min(i + BATCH_SIZE, data_length)
        x = data[i:end].to(torch.float32).to(device)
        y = label[i:end].to(torch.long).to(device)
        out = net(x)
        loss = criterion(out, y)
        total_loss += loss.item() * (end - i)
        pred = torch.argmax(out, dim=1)
        accuracy_num += (pred == y).sum().item()
    return accuracy_num / data_length, total_loss / data_length


def predict(image_path, device, net):
    """单张图片推理"""
    net.eval()
    if not os.path.exists(image_path):
        print(f"[错误] 文件不存在: {image_path}")
        return
    img = load_and_preprocess(image_path)
    if img is None:
        print(f"[错误] 无法读取图片: {image_path}")
        return
    x = torch.tensor(img).unsqueeze(0).to(torch.float32).to(device)
    out = net(x)
    _, result = torch.max(out, dim=1)
    label = "猫" if result.item() else "狗"
    print(f"预测结果为 {label}")


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    # ---- 1. 采样 & 生成数据 ----
    print("从 training_set 采样训练集...")
    cat_train = sample(cat_train_dir, cat_image_num)
    dog_train = sample(dog_train_dir, dog_image_num)
    train_data, train_label = generate_data(cat_train, dog_train)
    print(f"训练集: {train_data.shape}, 猫 {(train_label==1).sum().item()}, 狗 {(train_label==0).sum().item()}")

    print("从 training_set 采样验证集...")
    cat_val = sample(cat_train_dir, cat_val_num)
    dog_val = sample(dog_train_dir, dog_val_num)
    val_data, val_label = generate_data(cat_val, dog_val)
    print(f"验证集: {val_data.shape}, 猫 {(val_label==1).sum().item()}, 狗 {(val_label==0).sum().item()}")

    # 缓存
    torch.save(train_data, os.path.join(temp_data_root, "train_data.pth"))
    torch.save(train_label, os.path.join(temp_data_root, "train_label.pth"))
    torch.save(val_data, os.path.join(temp_data_root, "val_data.pth"))
    torch.save(val_label, os.path.join(temp_data_root, "val_label.pth"))

    # ---- 2. 构建模型 ----
    net = ResNet().to(device)

    # ---- 3. 训练 ----
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=LR_STEP, gamma=LR_GAMMA)
    criterion = torch.nn.CrossEntropyLoss()

    train_losses, val_losses, val_accs = [], [], []
    best_val_acc = 0

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(net, train_data, train_label, optimizer, criterion, device)
        val_acc, val_loss = evaluate(net, val_data, val_label, device)
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        lr_now = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch:3d}/{EPOCHS} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val Acc: {val_acc:.2%} | "
              f"LR: {lr_now:.2e}")

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(net.state_dict(), os.path.join(model_parameter_root, f'{net_name}.pt'))
            print(f"  >> 最佳模型已保存 (Val Acc: {best_val_acc:.2%})")

    print(f"\n训练完成! 最佳验证准确率: {best_val_acc:.2%}")

    # ---- 4. 绘制 loss 曲线 ----
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss', alpha=0.7)
    plt.plot(val_losses, label='Val Loss', alpha=0.7)
    plt.xlabel('Epoch'); plt.ylabel('Loss')
    plt.title('Loss Curve'); plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(val_accs, label='Val Accuracy', color='green')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy')
    plt.title('Validation Accuracy'); plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(loss_fig_root, f"{net_name}--loss.jpg"), dpi=100)
    plt.show()

    # ---- 5. 测试集评估（使用 test_set，不与训练集混用） ----
    print("\n从 test_set 加载测试集...")
    cat_test = sample(cat_test_dir, 400)
    dog_test = sample(dog_test_dir, 400)
    test_data, test_label = generate_data(cat_test, dog_test)
    torch.save(test_data, os.path.join(temp_data_root, "test_data.pth"))
    torch.save(test_label, os.path.join(temp_data_root, "test_label.pth"))
    print(f"测试集: {test_data.shape}, 猫 {(test_label==1).sum().item()}, 狗 {(test_label==0).sum().item()}")

    # 加载最佳模型
    net.load_state_dict(torch.load(os.path.join(model_parameter_root, f'{net_name}.pt'), weights_only=True))
    test_acc, test_loss = evaluate(net, test_data, test_label, device)
    print(f"测试准确率: {test_acc:.2%}  测试 Loss: {test_loss:.4f}")

    # ---- 6. 单张预测 ----
    image_path = os.path.join(cat_train_dir, 'cat.4001.jpg')
    predict(image_path, device, net)
