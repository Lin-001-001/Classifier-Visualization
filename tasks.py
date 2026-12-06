"""Complete the four original visualization tasks. Keep plotting separate from fitting."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# 配色
PALETTE = ["#1D67C8", "#C26010", "#007B58"]
CMAP_REGIONS = ListedColormap(PALETTE)
CLASS_NAMES = {0: "setosa", 1: "versicolor", 2: "virginica"}


def _reshape_like(values, xx):
    """将 values 整形为与 xx 相同的二维形状。"""
    arr = np.asarray(values)
    if arr.shape != xx.shape:
        arr = arr.reshape(xx.shape)
    return arr


def _as_prob_arrays(probabilities, n_classes, n_grid=None):
    """把概率数组拆成"每个类别一个数组"。"""
    # 兼容 list 或 tuple 类型的直接输入
    if isinstance(probabilities, (list, tuple)):
        return [np.asarray(p) for p in probabilities]

    arr = np.asarray(probabilities)
    # 兼容一维扁平数组
    if arr.ndim == 1:
        if n_grid is not None and arr.size == n_classes * n_grid:
            return list(arr.reshape(n_classes, n_grid))
        return [arr]
    # 兼容 (n_grid, n_classes) 形状（如 sklearn 的 predict_proba 输出）
    if arr.shape[-1] == n_classes:
        return [arr[..., k] for k in range(n_classes)]
    # 兼容 (n_classes, n_grid) 形状
    if arr.shape[0] == n_classes:
        return [arr[k] for k in range(n_classes)]
    raise ValueError(
        f"Cannot split probabilities of shape {arr.shape} into {n_classes} classes"
    )


def _binary_label_map(y, model=None):
    """把二分类标签映射为可读的物种名。"""
    uniq = set(np.unique(y))
    if uniq == {1, 2}:
        return {1: "versicolor", 2: "virginica"}
    if uniq == {0, 1}:
        return {0: "versicolor", 1: "virginica"}
    if model is not None and hasattr(model, "classes_"):
        classes = list(model.classes_)
        if uniq.issubset(set(classes)):
            names = ["versicolor", "virginica"]
            return dict(zip(classes, names[: len(classes)]))
    return {v: str(v) for v in uniq}

# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.
    # raise NotImplementedError("TODO A: 2D decision regions")

    region = _reshape_like(region, xx)
    X = np.asarray(X)
    y = np.asarray(y)

    classes = np.unique(region)
    # 将 levels 设在半整数处（如 -0.5, 0.5, 1.5），确保色带准确覆盖对应类别
    levels = np.arange(classes.min() - 0.5, classes.max() + 1.5, 1.0)
    ax.contourf(xx, yy, region, levels=levels, cmap=CMAP_REGIONS, alpha=0.3)

    uniq_y = np.unique(y)
    for cls in uniq_y:
        mask = y == cls
        ax.scatter(
            X[mask, 0], X[mask, 1],
            s=28, color=PALETTE[int(cls)], edgecolor="black", linewidth=0.6,
            label=CLASS_NAMES.get(int(cls), f"class {cls}"), zorder=3,
        )

    ax.set_title("Predicted regions and observed species")
    ax.set_xlabel("x₃ petal length (cm)")
    ax.set_ylabel("x₄ petal width (cm)")
    ax.legend(loc="best", fontsize="small")

# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.
    # raise NotImplementedError("TODO B: class probability maps")

    n_grid = int(np.prod(xx.shape))
    prob_list = _as_prob_arrays(probabilities, len(class_names), n_grid=n_grid)

    for ax, prob, name in zip(axes, prob_list, class_names):
        p = _reshape_like(prob, xx)
        # 设定固定的 vmin=0, vmax=1，保证不同物种的颜色映射在统一尺度下可比
        cf = ax.contourf(
            xx, yy, p,
            levels=np.linspace(0.0, 1.0, 11),
            cmap="viridis", vmin=0.0, vmax=1.0,
        )
        ax.set_title(f"Probability of {name}")
        ax.set_xlabel("x₃ petal length (cm)")
        ax.set_ylabel("x₄ petal width (cm)")
        plt.colorbar(cf, ax=ax, label="Probability")

# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
    # raise NotImplementedError("TODO C: 3D decision boundary")

    X = np.asarray(X, dtype=float)
    y = np.asarray(y)

    coef = np.ravel(model.coef_).astype(float)
    intercept = float(np.ravel(model.intercept_)[0])
    # 如果 x4 的权重为 0，则平面平行于 x4 轴，无法用 x2, x3 表示 x4
    if abs(coef[2]) < 1e-12:
        raise ValueError("Decision plane is parallel to the petal-width axis")

    ranges = X.max(axis=0) - X.min(axis=0)
    ranges[ranges == 0] = 1.0
    pad = 0.05 * ranges

    x2 = np.linspace(X[:, 0].min() - pad[0], X[:, 0].max() + pad[0], 20)
    x3 = np.linspace(X[:, 1].min() - pad[1], X[:, 1].max() + pad[1], 20)
    x2g, x3g = np.meshgrid(x2, x3)
    # 从线性方程 coef·x + intercept = 0 中解出 x4 的表达式
    x4g = -(coef[0] * x2g + coef[1] * x3g + intercept) / coef[2]

    ax.plot_surface(x2g, x3g, x4g, alpha=0.3, color="grey", edgecolor="none")

    labels = _binary_label_map(y, model)
    uniq_y = np.unique(y)
    for cls in uniq_y:
        mask = y == cls
        ax.scatter(
            X[mask, 0], X[mask, 1], X[mask, 2],
            s=20, color=PALETTE[int(cls)], edgecolor="black", linewidth=0.5,
            label=labels.get(cls, str(cls)), depthshade=False,
        )

    ax.set_title("P(virginica) = 0.5 decision plane")
    ax.set_xlabel("x₂ sepal width (cm)")
    ax.set_ylabel("x₃ petal length (cm)")
    # 手动设置 Z 轴标签旋转，防止标签重叠
    ax.zaxis.set_rotate_label(False) 
    ax.set_zlabel("x₄ petal width (cm)", rotation=90)
    ax.legend(loc="best", fontsize="small")

# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    # raise NotImplementedError("TODO D: 3D probability view")

    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    virginica_col = 1

    n = 12  # 提高网格密度，让点阵更充实
    ranges = X.max(axis=0) - X.min(axis=0)
    ranges[ranges == 0] = 1.0
    pad = 0.05 * ranges
    # 生成 3D 探针网格的各个维度坐标
    axis_vals = [
        np.linspace(X[:, d].min() - pad[d], X[:, d].max() + pad[d], n)
        for d in range(3)
    ]
    g2, g3, g4 = np.meshgrid(*axis_vals, indexing="ij")
    grid = np.column_stack([g2.ravel(), g3.ravel(), g4.ravel()])

    p_virginica = model.predict_proba(grid)[:, virginica_col]

    # 绘制极小的探针点，去掉边框，作为背景渲染
    sc = ax.scatter(
        g2.ravel(), g3.ravel(), g4.ravel(),
        c=p_virginica, cmap="viridis", vmin=0.0, vmax=1.0,
        s=10, alpha=0.5, edgecolors="none", depthshade=False
    )

    # 添加 P(virginica) = 0.5 决策平面
    coef = np.ravel(model.coef_).astype(float)
    intercept = float(np.ravel(model.intercept_)[0])
    if abs(coef[2]) >= 1e-12:
        # 严格限制平面的 x2 和 x3 范围在真实数据内
        x2_p = np.linspace(X[:, 0].min(), X[:, 0].max(), 50)
        x3_p = np.linspace(X[:, 1].min(), X[:, 1].max(), 50)
        x2g_p, x3g_p = np.meshgrid(x2_p, x3_p)
        x4g_p = -(coef[0] * x2g_p + coef[1] * x3g_p + intercept) / coef[2]
        
        # 裁剪关键：把超出 Z 轴（x4）上下限的部分设为 NaN，使平面不超出 3D 盒子
        z_min, z_max = axis_vals[2][0], axis_vals[2][-1]
        x4g_p = np.where((x4g_p < z_min) | (x4g_p > z_max), np.nan, x4g_p)
        
        # 画出被裁剪的半透明灰色平面
        ax.plot_surface(x2g_p, x3g_p, x4g_p, alpha=0.25, color="grey", edgecolor="none")

    # 绘制上了色的实测点
    labels = _binary_label_map(y, model)
    for cls in np.unique(y):
        mask = y == cls
        ax.scatter(
            X[mask, 0], X[mask, 1], X[mask, 2],
            s=40, color=PALETTE[int(cls)], edgecolors="black", linewidth=1.0,
            label=labels.get(cls, str(cls)), depthshade=False
        )

    # 强制 Z 轴（x4）范围，防止被平面的极端值拉长
    ax.set_zlim(axis_vals[2][0], axis_vals[2][-1])

    ax.set_title("P(virginica) on a 3D probe grid")
    ax.set_xlabel("x₂ sepal width (cm)")
    ax.set_ylabel("x₃ petal length (cm)")
    ax.zaxis.set_rotate_label(False) 
    ax.set_zlabel("x₄ petal width (cm)", rotation=90)
    
    # 调整颜色条，使用 pad 参数使其偏离坐标轴，避免遮挡右侧标签
    ax.figure.colorbar(sc, ax=ax, label="P(virginica)", shrink=0.6, pad=0.15)
    ax.legend(loc="best", fontsize="small")

# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    # raise NotImplementedError("Optional TODO: learning animation")
    
    W, b = state
    W = np.asarray(W, dtype=float)
    b = np.asarray(b, dtype=float)

    if isinstance(grid, (tuple, list)) and len(grid) == 2:
        xs, ys = np.asarray(grid[0], float), np.asarray(grid[1], float)
        pts = np.column_stack([xs.ravel(), ys.ravel()])
        xs2, ys2 = xs, ys
    else:
        pts = np.asarray(grid, dtype=float).reshape(-1, 2)
        xs2 = pts[:, 0].reshape(shape)
        ys2 = pts[:, 1].reshape(shape)

    logits = pts @ W.T + b
    # Softmax 前减去最大值，保证数值稳定性，避免 np.exp() 溢出
    logits -= logits.max(axis=1, keepdims=True)
    proba = np.exp(logits)
    proba /= proba.sum(axis=1, keepdims=True)
    region = proba.argmax(axis=1).reshape(shape)

    ax.contourf(xs2, ys2, region, levels=np.arange(-0.5, 3.5, 1.0),
                cmap=CMAP_REGIONS, alpha=0.3)

    X = np.asarray(X)
    y = np.asarray(y)
    uniq_y = np.unique(y)
    for cls in uniq_y:
        mask = y == cls
        ax.scatter(X[mask, 0], X[mask, 1], s=18, color=PALETTE[int(cls)],
                   edgecolor="black", linewidth=0.4,
                   label=CLASS_NAMES.get(int(cls), f"class {cls}"), zorder=3)

    ax.set_xlabel("x₃ petal length (standardised)")
    ax.set_ylabel("x₄ petal width (standardised)")
    ax.legend(loc="best", fontsize="small")