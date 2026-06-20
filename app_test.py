import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import torch
import torch.nn.functional as F
from PIL import Image, ImageTk
from model.ResNet import *
import os
import numpy as np
import threading


def select_image():
    """打开文件对话框选择图像并启动预测"""
    file_path = filedialog.askopenfilename(
        title="选择猫狗图片",
        filetypes=[("图片文件", "*.jpg *.jpeg *.png"), ("所有文件", "*.*")]
    )

    if not file_path:
        return  # 用户取消选择

    # 显示加载中提示
    result_label.config(text="正在预测...", fg="blue")

    # 在子线程中执行推理，避免阻塞 UI
    threading.Thread(target=predict, args=(file_path, device), daemon=True).start()


def predict(image_path, device):
    """在子线程中执行模型推理"""
    if not os.path.exists(image_path):
        root.after(0, lambda: result_label.config(text="文件不存在", fg="red"))
        return

    image_ = cv2.imread(image_path)
    if image_ is None:
        root.after(0, lambda: result_label.config(text="无法读取图片", fg="red"))
        return

    # 预处理：缩放、格式转换、归一化
    image_ = cv2.cvtColor(image_, cv2.COLOR_BGR2RGB)
    image_ = cv2.resize(image_, (224, 224))
    image_ = np.transpose(image_, (2, 0, 1)).astype(np.float32) / 255.0
    image_ = np.expand_dims(image_, axis=0)
    image_ = torch.tensor(image_).to(device)

    # 推理
    out = net(image_)
    prob = F.softmax(out, dim=1)
    conf, result = torch.max(prob, dim=1)
    result_text = "猫" if result.item() else "狗"
    display_text = f"预测结果: {result_text} (置信度 {conf.item():.1%})"

    # Tkinter 非线程安全，通过 root.after 回到主线程更新 UI
    root.after(0, lambda: result_label.config(text=display_text, fg="green"))

    # 在主线程显示图像
    root.after(0, lambda: display_image(image_path))


def display_image(image_path):
    """在主线程中显示选择的图片"""
    try:
        image = Image.open(image_path)
        # 按比例缩放到显示区域
        max_w, max_h = 350, 300
        w, h = image.size
        scale = min(max_w / w, max_h / h, 1.0)
        new_w, new_h = int(w * scale), int(h * scale)
        image = image.resize((new_w, new_h), Image.LANCZOS)

        photo = ImageTk.PhotoImage(image)
        image_label.config(image=photo)
        image_label.image = photo  # 保持引用，否则图像可能被回收
    except Exception as e:
        root.after(0, lambda: result_label.config(text=f"图片加载失败: {e}", fg="red"))


# ========== 初始化 ==========
model_parameter_dir = "./model_parameter"
root = tk.Tk()
root.title("猫狗识别 - ResNet")
root.resizable(False, False)

# 加载模型
net = ResNet()
model_path = os.path.join(model_parameter_dir, f"{net_name}.pt")
if not os.path.exists(model_path):
    messagebox.showerror("错误", f"模型文件未找到:\n{model_path}\n请先运行训练脚本。")
    exit(1)

net_parameter = torch.load(model_path, weights_only=True)
net.load_state_dict(net_parameter)
net.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net.to(device=device)

# 窗口居中
width, height = 500, 450
screen_w = root.winfo_screenwidth()
screen_h = root.winfo_screenheight()
x = (screen_w - width) // 2
y = (screen_h - height) // 2
root.geometry(f"{width}x{height}+{x}+{y}")

# UI 组件
select_button = tk.Button(root, text="选择图片", command=select_image,
                          width=15, height=1, font=("微软雅黑", 11))
select_button.place(x=30, y=15)

result_label = tk.Label(root, text="待识别...", fg="gray",
                        font=("微软雅黑", 12, "bold"))
result_label.place(x=180, y=15)

image_label = tk.Label(root, bg="#f0f0f0")
image_label.place(x=25, y=60)

root.mainloop()
