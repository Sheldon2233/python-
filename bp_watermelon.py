"""
标准BP算法与累积BP算法对比实验
使用西瓜数据集3.0训练单隐层神经网络
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# ==========================================
# 1. 准备并预处理西瓜数据集3.0
# ==========================================
data = [
    ['青绿', '蜷缩', '浊响', '清晰', '凹陷', '硬滑', 0.697, 0.460, 1],
    ['乌黑', '蜷缩', '沉闷', '清晰', '凹陷', '硬滑', 0.774, 0.376, 1],
    ['乌黑', '蜷缩', '浊响', '清晰', '凹陷', '硬滑', 0.634, 0.264, 1],
    ['青绿', '蜷缩', '沉闷', '清晰', '凹陷', '硬滑', 0.608, 0.318, 1],
    ['浅白', '蜷缩', '浊响', '清晰', '凹陷', '硬滑', 0.556, 0.215, 1],
    ['青绿', '稍蜷', '浊响', '清晰', '稍凹', '软粘', 0.403, 0.237, 1],
    ['乌黑', '稍蜷', '浊响', '稍糊', '稍凹', '软粘', 0.481, 0.149, 1],
    ['乌黑', '稍蜷', '浊响', '清晰', '稍凹', '硬滑', 0.437, 0.211, 1],
    ['乌黑', '稍蜷', '沉闷', '稍糊', '稍凹', '硬滑', 0.666, 0.091, 0],
    ['青绿', '硬挺', '清脆', '清晰', '平坦', '软粘', 0.243, 0.267, 0],
    ['浅白', '硬挺', '清脆', '模糊', '平坦', '硬滑', 0.245, 0.057, 0],
    ['浅白', '蜷缩', '浊响', '模糊', '平坦', '软粘', 0.343, 0.099, 0],
    ['青绿', '稍蜷', '浊响', '稍糊', '凹陷', '硬滑', 0.639, 0.161, 0],
    ['浅白', '稍蜷', '沉闷', '稍糊', '凹陷', '硬滑', 0.657, 0.198, 0],
    ['乌黑', '稍蜷', '浊响', '清晰', '稍凹', '软粘', 0.360, 0.370, 0],
    ['浅白', '蜷缩', '浊响', '模糊', '平坦', '硬滑', 0.593, 0.042, 0],
    ['青绿', '蜷缩', '沉闷', '稍糊', '稍凹', '硬滑', 0.719, 0.103, 0]
]
columns = ['色泽', '根蒂', '敲声', '纹理', '脐部', '触感', '密度', '含糖率', '好瓜']
df = pd.DataFrame(data, columns=columns)

# 离散特征编码（独热编码）
categorical_cols = ['色泽', '根蒂', '敲声', '纹理', '脐部', '触感']
continuous_cols = ['密度', '含糖率']

df_encoded = pd.get_dummies(df[categorical_cols], prefix=categorical_cols)
df_continuous = df[continuous_cols].copy()

# 连续特征归一化到 [0,1]
for col in continuous_cols:
    col_min = df_continuous[col].min()
    col_max = df_continuous[col].max()
    df_continuous[col] = (df_continuous[col] - col_min) / (col_max - col_min)

X = np.hstack([df_encoded.values.astype(float), df_continuous.values])
y = df['好瓜'].values.reshape(-1, 1).astype(float)

n_samples, n_features = X.shape
print(f"样本数: {n_samples}, 特征数: {n_features}")
print(f"正样本数: {y.sum().astype(int)}, 负样本数: {(1 - y).sum().astype(int)}")


# ==========================================
# 2. 神经网络组件
# ==========================================

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def sigmoid_deriv(output):
    """sigmoid导数: f'(x) = f(x)(1 - f(x))"""
    return output * (1.0 - output)


def init_weights(n_input, n_hidden, n_output, seed=42):
    """随机初始化权重和偏置到 [-0.5, 0.5]"""
    rng = np.random.RandomState(seed)
    W1 = rng.uniform(-0.5, 0.5, (n_input, n_hidden))   # 输入层→隐藏层权重
    b1 = rng.uniform(-0.5, 0.5, (1, n_hidden))          # 隐藏层偏置
    W2 = rng.uniform(-0.5, 0.5, (n_hidden, n_output))   # 隐藏层→输出层权重
    b2 = rng.uniform(-0.5, 0.5, (1, n_output))          # 输出层偏置
    return W1, b1, W2, b2


def forward(x, W1, b1, W2, b2):
    """前向传播，返回隐藏层和输出层激活值"""
    z1 = x @ W1 + b1
    h = sigmoid(z1)
    z2 = h @ W2 + b2
    o = sigmoid(z2)
    return h, o


def compute_loss(y_true, y_pred):
    """均方误差 MSE"""
    return 0.5 * np.mean(np.sum((y_true - y_pred) ** 2, axis=1))


# ==========================================
# 3. 标准BP算法（逐样本更新）
# ==========================================

def standard_bp(X, y, n_hidden=5, lr=0.1, max_epochs=5000, seed=42):
    """
    标准BP算法（随机梯度下降）
    每处理一个样本就更新一次权重
    """
    n_input = X.shape[1]
    n_output = y.shape[1]
    W1, b1, W2, b2 = init_weights(n_input, n_hidden, n_output, seed)

    loss_history = []

    for epoch in range(max_epochs):
        # 随机打乱样本顺序
        idx = np.random.RandomState(epoch).permutation(len(X))

        for i in idx:
            xi = X[i:i+1]   # shape (1, n_features)
            yi = y[i:i+1]   # shape (1, 1)

            # 前向传播
            h, o = forward(xi, W1, b1, W2, b2)

            # 输出层误差项 δ_k = o_k(1 - o_k)(y_k - o_k)
            delta_o = sigmoid_deriv(o) * (yi - o)         # (1, n_output)

            # 隐藏层误差项 δ_h = b_h(1 - b_h) * sum_k(w_hk * δ_k)
            delta_h = sigmoid_deriv(h) * (delta_o @ W2.T)  # (1, n_hidden)

            # 更新权重和偏置
            W2 += lr * h.T @ delta_o
            b2 += lr * delta_o
            W1 += lr * xi.T @ delta_h
            b1 += lr * delta_h

        # 每轮结束计算全量损失
        _, o_all = forward(X, W1, b1, W2, b2)
        loss = compute_loss(y, o_all)
        loss_history.append(loss)

    return W1, b1, W2, b2, loss_history


# ==========================================
# 4. 累积BP算法（批量更新）
# ==========================================

def cumulative_bp(X, y, n_hidden=5, lr=0.1, max_epochs=5000, seed=42):
    """
    累积BP算法（批量梯度下降）
    遍历所有样本后累积梯度，再统一更新权重
    """
    n_input = X.shape[1]
    n_output = y.shape[1]
    W1, b1, W2, b2 = init_weights(n_input, n_hidden, n_output, seed)

    loss_history = []

    for epoch in range(max_epochs):
        # 前向传播（全量）
        h, o = forward(X, W1, b1, W2, b2)

        # 计算全量损失
        loss = compute_loss(y, o)
        loss_history.append(loss)

        # 输出层误差项（全量）
        delta_o = sigmoid_deriv(o) * (y - o)           # (n_samples, n_output)

        # 隐藏层误差项（全量）
        delta_h = sigmoid_deriv(h) * (delta_o @ W2.T)  # (n_samples, n_hidden)

        # 累积梯度更新（取平均）
        W2 += lr * h.T @ delta_o / len(X)
        b2 += lr * delta_o.mean(axis=0, keepdims=True)
        W1 += lr * X.T @ delta_h / len(X)
        b1 += lr * delta_h.mean(axis=0, keepdims=True)

    return W1, b1, W2, b2, loss_history


# ==========================================
# 5. 训练与评估
# ==========================================

def evaluate(X, y, W1, b1, W2, b2, threshold=0.5):
    """计算准确率"""
    _, o = forward(X, W1, b1, W2, b2)
    pred = (o >= threshold).astype(int)
    acc = (pred == y).mean()
    return acc, pred.flatten()


np.random.seed(42)
N_HIDDEN = 5
LR = 0.1
MAX_EPOCHS = 5000

print("\n" + "="*50)
print("训练标准BP算法...")
W1_s, b1_s, W2_s, b2_s, loss_std = standard_bp(
    X, y, n_hidden=N_HIDDEN, lr=LR, max_epochs=MAX_EPOCHS, seed=42
)
acc_std, pred_std = evaluate(X, y, W1_s, b1_s, W2_s, b2_s)
print(f"标准BP  | 最终损失: {loss_std[-1]:.6f} | 训练准确率: {acc_std*100:.1f}%")

print("\n训练累积BP算法...")
W1_c, b1_c, W2_c, b2_c, loss_cum = cumulative_bp(
    X, y, n_hidden=N_HIDDEN, lr=LR, max_epochs=MAX_EPOCHS, seed=42
)
acc_cum, pred_cum = evaluate(X, y, W1_c, b1_c, W2_c, b2_c)
print(f"累积BP  | 最终损失: {loss_cum[-1]:.6f} | 训练准确率: {acc_cum*100:.1f}%")

# 打印预测详情
print("\n" + "="*50)
print("预测结果对比 (1=好瓜, 0=坏瓜):")
print(f"{'样本':>4} | {'真实标签':>6} | {'标准BP预测':>8} | {'累积BP预测':>8}")
print("-" * 38)
for i in range(len(y)):
    print(f"{i+1:>4} | {int(y[i,0]):>6} | {pred_std[i]:>8} | {pred_cum[i]:>8}")

print("-" * 38)
print(f"{'准确率':>4} | {'':>6} | {acc_std*100:>7.1f}% | {acc_cum*100:>7.1f}%")


# ==========================================
# 6. 可视化对比
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 图1: 损失曲线对比
ax1 = axes[0]
ax1.plot(loss_std, label='Standard BP (online)', color='steelblue', linewidth=1.5, alpha=0.85)
ax1.plot(loss_cum, label='Cumulative BP (batch)', color='tomato', linewidth=1.5, alpha=0.85)
ax1.set_xlabel('Epoch')
ax1.set_ylabel('MSE Loss')
ax1.set_title('Loss Curve Comparison\n(Watermelon Dataset 3.0)')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.set_yscale('log')

# 图2: 收敛速度对比（以损失阈值为横轴）
ax2 = axes[1]
thresholds = np.logspace(-3, np.log10(max(loss_std[0], loss_cum[0])), 200)[::-1]

epochs_std, epochs_cum = [], []
for th in thresholds:
    # 找第一次低于阈值的epoch
    arr_s = np.array(loss_std)
    arr_c = np.array(loss_cum)
    idx_s = np.where(arr_s <= th)[0]
    idx_c = np.where(arr_c <= th)[0]
    epochs_std.append(idx_s[0] + 1 if len(idx_s) else MAX_EPOCHS)
    epochs_cum.append(idx_c[0] + 1 if len(idx_c) else MAX_EPOCHS)

ax2.plot(thresholds, epochs_std, label='Standard BP', color='steelblue', linewidth=1.5)
ax2.plot(thresholds, epochs_cum, label='Cumulative BP', color='tomato', linewidth=1.5)
ax2.set_xlabel('Loss Threshold')
ax2.set_ylabel('Epochs to Converge')
ax2.set_title('Convergence Speed Comparison\n(Epochs needed to reach loss threshold)')
ax2.set_xscale('log')
ax2.invert_xaxis()
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('bp_comparison.png', dpi=150, bbox_inches='tight')
print("\n图像已保存至 bp_comparison.png")
plt.show()

# ==========================================
# 7. 算法特性总结
# ==========================================
print("\n" + "="*50)
print("算法特性对比总结:")
print(f"  标准BP (在线/随机):")
print(f"    - 每个样本更新一次权重，参数更新频繁")
print(f"    - 损失曲线波动较大，但可能更快跳出局部极小")
print(f"    - 适合大数据集（流式学习）")
print(f"    - 最终MSE损失: {loss_std[-1]:.6f}")
print(f"    - 训练准确率: {acc_std*100:.1f}%")
print()
print(f"  累积BP (批量):")
print(f"    - 所有样本梯度累积后统一更新，曲线更平滑")
print(f"    - 每轮计算量更大，但参数更新更稳定")
print(f"    - 更容易收敛到全局最优（凸问题）")
print(f"    - 最终MSE损失: {loss_cum[-1]:.6f}")
print(f"    - 训练准确率: {acc_cum*100:.1f}%")
