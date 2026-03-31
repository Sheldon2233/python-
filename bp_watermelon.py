"""
标准BP算法与累积BP算法对比实验
使用西瓜数据集3.0训练单隐层神经网络
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from matplotlib import font_manager

# 配置中文字体
font_path = '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'
prop = font_manager.FontProperties(fname=font_path)
font_manager.fontManager.addfont(font_path)
matplotlib.rcParams['font.family'] = prop.get_name()
matplotlib.rcParams['axes.unicode_minus'] = False
# 负号用 ASCII 连字符替代，避免字体缺字符警告
plt.rcParams['axes.unicode_minus'] = False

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

# 离散特征独热编码
categorical_cols = ['色泽', '根蒂', '敲声', '纹理', '脐部', '触感']
continuous_cols  = ['密度', '含糖率']

df_encoded   = pd.get_dummies(df[categorical_cols], prefix=categorical_cols)
df_continous = df[continuous_cols].copy()

# 连续特征归一化到 [0, 1]
for col in continuous_cols:
    vmin, vmax = df_continous[col].min(), df_continous[col].max()
    df_continous[col] = (df_continous[col] - vmin) / (vmax - vmin)

X = np.hstack([df_encoded.values.astype(float), df_continous.values])
y = df['好瓜'].values.reshape(-1, 1).astype(float)

n_samples, n_features = X.shape
print(f"样本数: {n_samples}, 特征维度: {n_features}")
print(f"正样本(好瓜): {int(y.sum())}  负样本(坏瓜): {int((1-y).sum())}")


# ==========================================
# 2. 神经网络基础组件
# ==========================================

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

def sigmoid_deriv(out):
    """sigmoid导数: f'= f(1-f)"""
    return out * (1.0 - out)

def init_weights(n_in, n_hid, n_out, seed=42):
    """权重和偏置均匀初始化到 [-0.5, 0.5]"""
    rng = np.random.RandomState(seed)
    W1 = rng.uniform(-0.5, 0.5, (n_in,  n_hid))
    b1 = rng.uniform(-0.5, 0.5, (1,     n_hid))
    W2 = rng.uniform(-0.5, 0.5, (n_hid, n_out))
    b2 = rng.uniform(-0.5, 0.5, (1,     n_out))
    return W1, b1, W2, b2

def forward(x, W1, b1, W2, b2):
    h = sigmoid(x @ W1 + b1)
    o = sigmoid(h @ W2 + b2)
    return h, o

def mse(y_true, y_pred):
    return 0.5 * np.mean(np.sum((y_true - y_pred) ** 2, axis=1))


# ==========================================
# 3. 标准BP算法（逐样本更新权重）
# ==========================================

def standard_bp(X, y, n_hidden=5, lr=0.1, max_epochs=5000, seed=42):
    """
    标准BP：每输入一个样本即计算梯度并更新权重。
    对应《机器学习》(周志华) 式(5.11)-(5.14)
    """
    W1, b1, W2, b2 = init_weights(X.shape[1], n_hidden, y.shape[1], seed)
    loss_hist = []

    for epoch in range(max_epochs):
        perm = np.random.RandomState(epoch).permutation(len(X))
        for i in perm:
            xi = X[i:i+1]        # (1, d)
            yi = y[i:i+1]        # (1, 1)

            h, o = forward(xi, W1, b1, W2, b2)

            # 输出层残差 δ_k = ô_k(1-ô_k)(y_k - ô_k)
            g = sigmoid_deriv(o) * (yi - o)          # (1, n_out)
            # 隐藏层残差 δ_h = b̂_h(1-b̂_h) Σ_k w_hk δ_k
            e = sigmoid_deriv(h) * (g @ W2.T)        # (1, n_hid)

            W2 += lr * h.T @ g
            b2 += lr * g
            W1 += lr * xi.T @ e
            b1 += lr * e

        _, o_all = forward(X, W1, b1, W2, b2)
        loss_hist.append(mse(y, o_all))

    return W1, b1, W2, b2, loss_hist


# ==========================================
# 4. 累积BP算法（全样本累积后统一更新）
# ==========================================

def cumulative_bp(X, y, n_hidden=5, lr=0.1, max_epochs=5000, seed=42):
    """
    累积BP：先对所有样本求梯度的均值，再更新一次权重。
    对应《机器学习》(周志华) 式(5.15)
    """
    W1, b1, W2, b2 = init_weights(X.shape[1], n_hidden, y.shape[1], seed)
    loss_hist = []

    for epoch in range(max_epochs):
        h, o = forward(X, W1, b1, W2, b2)
        loss_hist.append(mse(y, o))

        g = sigmoid_deriv(o) * (y - o)              # (N, n_out)
        e = sigmoid_deriv(h) * (g @ W2.T)           # (N, n_hid)

        # 累积（均值）更新
        W2 += lr * h.T @ g / len(X)
        b2 += lr * g.mean(axis=0, keepdims=True)
        W1 += lr * X.T @ e / len(X)
        b1 += lr * e.mean(axis=0, keepdims=True)

    return W1, b1, W2, b2, loss_hist


# ==========================================
# 5. 训练 & 评估
# ==========================================

def evaluate(X, y, W1, b1, W2, b2, thr=0.5):
    _, o = forward(X, W1, b1, W2, b2)
    pred = (o >= thr).astype(int)
    acc  = (pred == y).mean()
    return acc, pred.flatten(), o.flatten()

N_HIDDEN   = 5
LR         = 0.1
MAX_EPOCHS = 5000

print("\n" + "="*50)
print("训练标准BP算法（逐样本更新）...")
W1s, b1s, W2s, b2s, loss_std = standard_bp(X, y, N_HIDDEN, LR, MAX_EPOCHS)
acc_std, pred_std, prob_std   = evaluate(X, y, W1s, b1s, W2s, b2s)
print(f"  最终MSE: {loss_std[-1]:.6f}  |  训练准确率: {acc_std*100:.1f}%")

print("\n训练累积BP算法（批量累积更新）...")
W1c, b1c, W2c, b2c, loss_cum = cumulative_bp(X, y, N_HIDDEN, LR, MAX_EPOCHS)
acc_cum, pred_cum, prob_cum   = evaluate(X, y, W1c, b1c, W2c, b2c)
print(f"  最终MSE: {loss_cum[-1]:.6f}  |  训练准确率: {acc_cum*100:.1f}%")

# 控制台预测对比表
print("\n" + "="*50)
print("各样本预测结果对比（1=好瓜，0=坏瓜）：")
print(f"{'编号':>4}  {'真实':>4}  {'标准BP':>6}  {'累积BP':>6}")
print("-" * 30)
labels = y.flatten().astype(int)
for i in range(len(y)):
    mark = "←错" if pred_std[i] != labels[i] or pred_cum[i] != labels[i] else ""
    print(f"{i+1:>4}  {labels[i]:>4}  {pred_std[i]:>6}  {pred_cum[i]:>6}  {mark}")
print("-" * 30)
print(f"{'准确率':>4}        {acc_std*100:>5.1f}%  {acc_cum*100:>5.1f}%")


# ==========================================
# 6. 中文可视化（2×2 子图）
# ==========================================

sample_ids = np.arange(1, len(y) + 1)
COLOR_STD  = '#2196F3'   # 蓝色 → 标准BP
COLOR_CUM  = '#F44336'   # 红色 → 累积BP

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('标准BP算法与累积BP算法对比\n（西瓜数据集3.0，单隐层网络）',
             fontsize=15, fontweight='bold')

# ── 子图①：训练误差曲线（对数坐标）──────────────────────
ax1 = axes[0, 0]
ax1.plot(loss_std, color=COLOR_STD, linewidth=1.5, label='标准BP（逐样本更新）')
ax1.plot(loss_cum, color=COLOR_CUM, linewidth=1.5, label='累积BP（批量更新）')
ax1.set_yscale('log')
ax1.set_xlabel('训练轮次（Epoch）', fontsize=11)
ax1.set_ylabel('均方误差 MSE（对数坐标）', fontsize=11)
ax1.set_title('① 训练误差曲线', fontsize=13, fontweight='bold')
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)
# 标注终值
ax1.annotate(f'标准BP终值: {loss_std[-1]:.5f}',
             xy=(MAX_EPOCHS-1, loss_std[-1]),
             xytext=(MAX_EPOCHS*0.55, loss_std[-1]*10),
             arrowprops=dict(arrowstyle='->', color=COLOR_STD),
             color=COLOR_STD, fontsize=9)
ax1.annotate(f'累积BP终值: {loss_cum[-1]:.5f}',
             xy=(MAX_EPOCHS-1, loss_cum[-1]),
             xytext=(MAX_EPOCHS*0.55, loss_cum[-1]*0.25),
             arrowprops=dict(arrowstyle='->', color=COLOR_CUM),
             color=COLOR_CUM, fontsize=9)

# ── 子图②：各样本预测概率对比 ────────────────────────────
ax2 = axes[0, 1]
w = 0.35
xp = np.arange(len(sample_ids))
bars1 = ax2.bar(xp - w/2, prob_std, w, color=COLOR_STD, alpha=0.8,
                label='标准BP预测概率', edgecolor='white')
bars2 = ax2.bar(xp + w/2, prob_cum, w, color=COLOR_CUM, alpha=0.8,
                label='累积BP预测概率', edgecolor='white')
ax2.axhline(0.5, color='gray', linestyle='--', linewidth=1.2, label='判决阈值 0.5')

# 边框颜色：绿=好瓜 橙=坏瓜（真实标签）
for i, (ba, bb) in enumerate(zip(bars1, bars2)):
    ec = '#4CAF50' if labels[i] == 1 else '#FF9800'
    for bar in (ba, bb):
        bar.set_edgecolor(ec)
        bar.set_linewidth(2.0)

ax2.set_xticks(xp)
ax2.set_xticklabels([str(s) for s in sample_ids], fontsize=9)
ax2.set_xlabel('样本编号', fontsize=11)
ax2.set_ylabel('预测概率', fontsize=11)
ax2.set_title('② 各样本预测概率对比\n（边框：绿色=好瓜，橙色=坏瓜）',
              fontsize=13, fontweight='bold')
ax2.legend(fontsize=9)
ax2.set_ylim(0, 1.15)
ax2.grid(True, axis='y', alpha=0.3)

# ── 子图③：收敛速度对比 ──────────────────────────────────
ax3 = axes[1, 0]
thresholds = np.logspace(-3, np.log10(max(loss_std[0], loss_cum[0])), 300)[::-1]
arr_s, arr_c = np.array(loss_std), np.array(loss_cum)
ep_std, ep_cum = [], []
for th in thresholds:
    is_ = np.where(arr_s <= th)[0]
    ic_ = np.where(arr_c <= th)[0]
    ep_std.append(is_[0] + 1 if len(is_) else MAX_EPOCHS)
    ep_cum.append(ic_[0] + 1 if len(ic_) else MAX_EPOCHS)

ax3.plot(thresholds, ep_std, color=COLOR_STD, linewidth=2, label='标准BP')
ax3.plot(thresholds, ep_cum, color=COLOR_CUM, linewidth=2, label='累积BP')
ax3.fill_between(thresholds, ep_std, ep_cum,
                 where=[s < c for s, c in zip(ep_std, ep_cum)],
                 color=COLOR_STD, alpha=0.12, label='标准BP更快区域')
ax3.set_xscale('log')
ax3.invert_xaxis()
ax3.set_xlabel('损失阈值（越小越难收敛）', fontsize=11)
ax3.set_ylabel('达到阈值所需轮次', fontsize=11)
ax3.set_title('③ 收敛速度对比', fontsize=13, fontweight='bold')
ax3.legend(fontsize=10)
ax3.grid(True, alpha=0.3)

# ── 子图④：准确率与最终损失汇总 ─────────────────────────
ax4 = axes[1, 1]
metrics   = ['训练准确率 (%)', '最终MSE (×100)']
vals_std  = [acc_std * 100, loss_std[-1] * 100]
vals_cum  = [acc_cum * 100, loss_cum[-1] * 100]
xm = np.arange(len(metrics))
bar_s = ax4.bar(xm - 0.22, vals_std, 0.4, label='标准BP', color=COLOR_STD, alpha=0.85)
bar_c = ax4.bar(xm + 0.22, vals_cum, 0.4, label='累积BP', color=COLOR_CUM, alpha=0.85)
for bar, val in zip(list(bar_s) + list(bar_c), vals_std + vals_cum):
    ax4.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.3,
             f'{val:.2f}', ha='center', va='bottom',
             fontsize=11, fontweight='bold')
ax4.set_xticks(xm)
ax4.set_xticklabels(metrics, fontsize=11)
ax4.set_ylabel('数值', fontsize=11)
ax4.set_title('④ 最终性能对比', fontsize=13, fontweight='bold')
ax4.legend(fontsize=10)
ax4.set_ylim(0, max(vals_std + vals_cum) * 1.2)
ax4.grid(True, axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('bp_comparison.png', dpi=150, bbox_inches='tight')
print("\n图像已保存至 bp_comparison.png")
plt.show()

# ==========================================
# 7. 算法特性总结
# ==========================================
print("\n" + "="*50)
print("算法对比总结：")
print("  【标准BP — 逐样本更新】")
print(f"    每处理一个样本即更新权重，每轮更新 {n_samples} 次")
print(f"    损失曲线波动较大，但可快速逃离局部极小")
print(f"    最终MSE = {loss_std[-1]:.6f}，训练准确率 = {acc_std*100:.1f}%")
print()
print("  【累积BP — 批量累积更新】")
print(f"    遍历全部样本后统一更新一次，每轮仅更新 1 次")
print(f"    损失曲线平滑单调，参数更新更稳定")
print(f"    最终MSE = {loss_cum[-1]:.6f}，训练准确率 = {acc_cum*100:.1f}%")
