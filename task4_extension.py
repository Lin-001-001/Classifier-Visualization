"""Task4 扩展脚本：回放保存的分类器状态"""
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from matplotlib.colors import ListedColormap

# 与 tasks.py 保持一致的配色
PALETTE = ["#1D67C8", "#C26010", "#007B58"]
CMAP_REGIONS = ListedColormap(PALETTE)
CLASS_NAMES = ["setosa", "versicolor", "virginica"]

def main():
    iris = load_iris()
    X_2d = iris.data[:, 2:4]  # 使用 petal length 和 petal width
    y = iris.target
    train_idx, val_idx = train_test_split(
        np.arange(len(y)), test_size=0.3, stratify=y, random_state=42
    )
    scaler = StandardScaler().fit(X_2d[train_idx])

    # 读取保存的权重状态和准确率历史
    states = np.load("data/learning_states.npz")
    weights = states["weights"]
    biases = states["biases"]
    history = pd.read_csv("data/learning_history.csv")

    # 生成二维网格
    xx, yy = np.meshgrid(
        np.linspace(X_2d[:, 0].min() - 0.5, X_2d[:, 0].max() + 0.5, 200),
        np.linspace(X_2d[:, 1].min() - 0.5, X_2d[:, 1].max() + 0.5, 200)
    )
    grid_raw = np.c_[xx.ravel(), yy.ravel()]
    grid_scaled = scaler.transform(grid_raw)

    # 4. 绘制 Epoch 0, 15, 300 的决策边界演化图
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    epochs_to_plot = [0, 15, 300]

    for ax, epoch in zip(axes, epochs_to_plot):
        W, b = weights[epoch], biases[epoch]
        
        # 根据 W 的形状灵活处理矩阵乘法
        if W.shape == (2, 3):
            logits = grid_scaled @ W + b
        else:
            logits = grid_scaled @ W.T + b
            
        # 计算当前 epoch 的预测类别
        region = logits.argmax(axis=1).reshape(xx.shape)
        
        # 绘制半透明区域
        ax.contourf(xx, yy, region, levels=np.arange(-0.5, 3.5, 1.0), cmap=CMAP_REGIONS, alpha=0.3)
        
        # 绘制固定的散点数据
        for cls, color in zip(range(3), PALETTE):
            mask = y == cls
            ax.scatter(X_2d[mask, 0], X_2d[mask, 1], s=20, color=color, label=CLASS_NAMES[cls], edgecolor="black", linewidth=0.3)
            
        ax.set_title(f"Epoch {epoch}")
        ax.set_xlabel("Petal length x₃ (cm)")
        ax.set_ylabel("Petal width x₄ (cm)")
        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())

    axes[0].legend(loc="upper left", fontsize="small")
    fig.savefig("outputs/task4_replay.png", dpi=160)
    plt.close(fig)

    # 5. 绘制准确率变化曲线图
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    
    # 获取列名（兼容不同命名）
    cols = history.columns.tolist()
    train_col = 'train_accuracy' if 'train_accuracy' in cols else ('train_acc' if 'train_acc' in cols else cols[1])
    val_col = 'val_accuracy' if 'val_accuracy' in cols else ('val_acc' if 'val_acc' in cols else cols[2])

    ax.plot(history[train_col], label="Training examples", color="#1D67C8", linewidth=2)
    ax.plot(history[val_col], label="Validation examples", color="#C26010", linewidth=2, linestyle="--")
    
    ax.set_xlabel("Epoch (one pass through training examples)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend()
    
    fig.savefig("outputs/task4_accuracy.png", dpi=160)
    plt.close(fig)

    print("Task4 extension has saved in outputs/task4_replay.png and outputs/task4_accuracy.png")

if __name__ == "__main__":
    main()