"""
生成BP算法实验报告 (docx格式)
"""

from docx import Document
from docx.shared import Pt, Cm, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import os

doc = Document()

# ── 全局字体设置（中文宋体/英文Times New Roman）──────────────
style = doc.styles['Normal']
style.font.name = 'Times New Roman'
style.font.size = Pt(11)
style._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')

# 页边距
section = doc.sections[0]
section.top_margin    = Cm(2.5)
section.bottom_margin = Cm(2.5)
section.left_margin   = Cm(3.0)
section.right_margin  = Cm(2.5)


def set_font(run, cn='宋体', en='Times New Roman', size=11, bold=False, color=None):
    run.font.name = en
    run.font.size = Pt(size)
    run.font.bold = bold
    run._element.rPr.rFonts.set(qn('w:eastAsia'), cn)
    if color:
        run.font.color.rgb = RGBColor(*color)


def add_heading(doc, text, level=1):
    p = doc.add_heading('', level=level)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(text)
    sizes = {1: 16, 2: 13, 3: 12}
    set_font(run, cn='黑体', en='Arial', size=sizes.get(level, 12),
             bold=True, color=(31, 73, 125) if level == 1 else (54, 95, 145) if level == 2 else (79, 129, 189))
    return p


def add_para(doc, text, indent=False, spacing_after=6):
    p = doc.add_paragraph()
    if indent:
        p.paragraph_format.first_line_indent = Cm(0.74)
    p.paragraph_format.space_after = Pt(spacing_after)
    p.paragraph_format.line_spacing = Pt(20)
    run = p.add_run(text)
    set_font(run)
    return p


def add_code_block(doc, code_text):
    """添加灰底等宽代码块"""
    for line in code_text.strip().split('\n'):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after  = Pt(0)
        p.paragraph_format.left_indent  = Cm(0.5)
        # 灰色背景
        pPr = p._element.get_or_add_pPr()
        shd = OxmlElement('w:shd')
        shd.set(qn('w:val'), 'clear')
        shd.set(qn('w:color'), 'auto')
        shd.set(qn('w:fill'), 'F2F2F2')
        pPr.append(shd)
        run = p.add_run(line if line else ' ')
        run.font.name = 'Courier New'
        run.font.size = Pt(9.5)
        run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
        run.font.color.rgb = RGBColor(0x1F, 0x1F, 0x1F)
    doc.add_paragraph()  # 代码块后空行


def set_table_border(table):
    """给表格加细边框"""
    tbl = table._tbl
    tblPr = tbl.tblPr
    tblBorders = OxmlElement('w:tblBorders')
    for border_name in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        border = OxmlElement(f'w:{border_name}')
        border.set(qn('w:val'), 'single')
        border.set(qn('w:sz'), '4')
        border.set(qn('w:space'), '0')
        border.set(qn('w:color'), 'B0B0B0')
        tblBorders.append(border)
    tblPr.append(tblBorders)


def shade_row(row, fill='DDEEFF'):
    for cell in row.cells:
        tcPr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement('w:shd')
        shd.set(qn('w:val'), 'clear')
        shd.set(qn('w:color'), 'auto')
        shd.set(qn('w:fill'), fill)
        tcPr.append(shd)


# ════════════════════════════════════════════════════════════
# 标题页
# ════════════════════════════════════════════════════════════
doc.add_paragraph()
doc.add_paragraph()
title_p = doc.add_paragraph()
title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = title_p.add_run('BP神经网络实验报告')
set_font(r, cn='黑体', en='Arial', size=22, bold=True, color=(31, 73, 125))

sub_p = doc.add_paragraph()
sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r2 = sub_p.add_run('——基于西瓜数据集3.0的标准BP与累积BP算法对比')
set_font(r2, cn='仿宋', en='Arial', size=13, color=(89, 89, 89))

doc.add_paragraph()
info_p = doc.add_paragraph()
info_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r3 = info_p.add_run('实验环境：Python 3 · NumPy · 单隐层前馈网络\n日期：2026年3月')
set_font(r3, size=11, color=(89, 89, 89))

doc.add_page_break()


# ════════════════════════════════════════════════════════════
# 一、数据集信息
# ════════════════════════════════════════════════════════════
add_heading(doc, '一、数据集信息', level=1)

add_para(doc,
    '本实验使用《机器学习》（周志华著）书中的西瓜数据集3.0，'
    '共17个样本、8个原始特征（6个离散特征+2个连续特征），目标标签为"好瓜"（1）或"坏瓜"（0）。',
    indent=True)

add_heading(doc, '1.1 原始特征说明', level=2)

feat_data = [
    ('色泽', '离散', '青绿 / 乌黑 / 浅白', '外观颜色'),
    ('根蒂', '离散', '蜷缩 / 稍蜷 / 硬挺', '根蒂形状'),
    ('敲声', '离散', '浊响 / 沉闷 / 清脆', '敲击声音'),
    ('纹理', '离散', '清晰 / 稍糊 / 模糊', '表面纹理'),
    ('脐部', '离散', '凹陷 / 稍凹 / 平坦', '脐部形态'),
    ('触感', '离散', '硬滑 / 软粘',         '表面触感'),
    ('密度', '连续', '[0.243, 0.774]',       '质量/体积比'),
    ('含糖率', '连续', '[0.042, 0.460]',     '含糖量比例'),
]

table = doc.add_table(rows=1, cols=4)
table.style = 'Table Grid'
set_table_border(table)
hdr = table.rows[0]
shade_row(hdr, 'D6E4F0')
for cell, txt in zip(hdr.cells, ['特征名称', '类型', '取值范围/类别', '说明']):
    cell.text = txt
    cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cell.paragraphs[0].runs[0]
    set_font(r, cn='黑体', en='Arial', size=10, bold=True)

for i, row_data in enumerate(feat_data):
    row = table.add_row()
    if i % 2 == 0:
        shade_row(row, 'F7FBFF')
    for cell, val in zip(row.cells, row_data):
        cell.text = val
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_font(cell.paragraphs[0].runs[0], size=10)

doc.add_paragraph()

add_heading(doc, '1.2 数据集统计', level=2)

stat_data = [
    ('总样本数', '17'),
    ('好瓜（正样本）', '8'),
    ('坏瓜（负样本）', '9'),
    ('原始特征数', '8（6离散+2连续）'),
    ('预处理后特征维度', '19（独热编码+归一化）'),
    ('目标变量', '好瓜（1）/ 坏瓜（0）'),
]

table2 = doc.add_table(rows=1, cols=2)
set_table_border(table2)
shade_row(table2.rows[0], 'D6E4F0')
for cell, txt in zip(table2.rows[0].cells, ['统计项', '数值/说明']):
    cell.text = txt
    cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cell.paragraphs[0].runs[0]
    set_font(r, cn='黑体', en='Arial', size=10, bold=True)

for i, (k, v) in enumerate(stat_data):
    row = table2.add_row()
    if i % 2 == 0:
        shade_row(row, 'F7FBFF')
    row.cells[0].text = k
    row.cells[1].text = v
    for cell in row.cells:
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_font(cell.paragraphs[0].runs[0], size=10)

doc.add_paragraph()

add_heading(doc, '1.3 预处理方法', level=2)
add_para(doc,
    '（1）离散特征：采用独热编码（One-Hot Encoding）。'
    '6个离散特征共展开为17个二值特征列。', indent=True)
add_para(doc,
    '（2）连续特征（密度、含糖率）：采用最大-最小归一化，'
    '将数值映射到 [0, 1] 区间，公式为 x\' = (x − x_min) / (x_max − x_min)。',
    indent=True)
add_para(doc,
    '（3）预处理后网络输入维度为 19，输出维度为 1（好瓜概率），'
    '隐藏层神经元数设为 5，激活函数为 Sigmoid。',
    indent=True)


# ════════════════════════════════════════════════════════════
# 二、算法原理与关键代码
# ════════════════════════════════════════════════════════════
add_heading(doc, '二、算法原理与关键代码', level=1)

add_para(doc,
    '本实验实现单隐层前馈网络，包含输入层（19节点）、隐藏层（5节点）、'
    '输出层（1节点）。损失函数采用均方误差（MSE），'
    '激活函数为 Sigmoid。两种算法的区别仅在于权重更新的时机。',
    indent=True)

# 2.1 公共组件
add_heading(doc, '2.1 公共组件（前向传播与权重初始化）', level=2)
add_code_block(doc, '''\
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

def sigmoid_deriv(out):
    """Sigmoid导数: f\'(x) = f(x)(1 - f(x))"""
    return out * (1.0 - out)

def init_weights(n_in, n_hid, n_out, seed=42):
    """权重和偏置均匀初始化到 [-0.5, 0.5]"""
    rng = np.random.RandomState(seed)
    W1 = rng.uniform(-0.5, 0.5, (n_in,  n_hid))   # 输入层→隐藏层
    b1 = rng.uniform(-0.5, 0.5, (1,     n_hid))    # 隐藏层偏置
    W2 = rng.uniform(-0.5, 0.5, (n_hid, n_out))    # 隐藏层→输出层
    b2 = rng.uniform(-0.5, 0.5, (1,     n_out))    # 输出层偏置
    return W1, b1, W2, b2

def forward(x, W1, b1, W2, b2):
    h = sigmoid(x @ W1 + b1)   # 隐藏层输出
    o = sigmoid(h @ W2 + b2)   # 输出层输出
    return h, o

def mse(y_true, y_pred):
    return 0.5 * np.mean(np.sum((y_true - y_pred) ** 2, axis=1))
''')

# 2.2 标准BP
add_heading(doc, '2.2 标准BP算法（逐样本更新）', level=2)
add_para(doc,
    '标准BP算法（随机梯度下降）：每读入一个训练样本，即计算该样本的误差梯度并立刻更新所有权重与偏置。'
    '每轮（Epoch）共执行 N 次权重更新（N 为样本数）。',
    indent=True)
add_para(doc,
    '核心误差项公式（对应周志华《机器学习》式5.11–5.14）：',
    indent=True)
add_para(doc,
    '    输出层误差项：g_k = ô_k(1 − ô_k)(y_k − ô_k)')
add_para(doc,
    '    隐藏层误差项：e_h = b̂_h(1 − b̂_h) · Σ_k w_{hk} · g_k')

add_code_block(doc, '''\
def standard_bp(X, y, n_hidden=5, lr=0.1, max_epochs=5000, seed=42):
    W1, b1, W2, b2 = init_weights(X.shape[1], n_hidden, y.shape[1], seed)
    loss_hist = []

    for epoch in range(max_epochs):
        perm = np.random.RandomState(epoch).permutation(len(X))
        for i in perm:
            xi, yi = X[i:i+1], y[i:i+1]          # 取单个样本

            h, o = forward(xi, W1, b1, W2, b2)

            # 误差项
            g = sigmoid_deriv(o) * (yi - o)        # 输出层 δ
            e = sigmoid_deriv(h) * (g @ W2.T)      # 隐藏层 δ

            # 立即更新权重（逐样本）
            W2 += lr * h.T @ g
            b2 += lr * g
            W1 += lr * xi.T @ e
            b1 += lr * e

        _, o_all = forward(X, W1, b1, W2, b2)
        loss_hist.append(mse(y, o_all))            # 记录全量损失

    return W1, b1, W2, b2, loss_hist
''')

# 2.3 累积BP
add_heading(doc, '2.3 累积BP算法（批量累积更新）', level=2)
add_para(doc,
    '累积BP算法（批量梯度下降）：先对所有样本计算误差梯度并累积，'
    '遍历完整个训练集后统一更新一次权重与偏置。'
    '每轮仅执行 1 次权重更新。',
    indent=True)
add_para(doc,
    '对应周志华《机器学习》式5.15，权重更新量取所有样本梯度的均值：',
    indent=True)
add_para(doc,
    '    ΔW = η · (1/N) · Σ_k ΔW^k')

add_code_block(doc, '''\
def cumulative_bp(X, y, n_hidden=5, lr=0.1, max_epochs=5000, seed=42):
    W1, b1, W2, b2 = init_weights(X.shape[1], n_hidden, y.shape[1], seed)
    loss_hist = []

    for epoch in range(max_epochs):
        h, o = forward(X, W1, b1, W2, b2)         # 全量前向传播
        loss_hist.append(mse(y, o))

        # 全量误差项
        g = sigmoid_deriv(o) * (y - o)             # (N, n_out)
        e = sigmoid_deriv(h) * (g @ W2.T)          # (N, n_hid)

        # 累积梯度均值后统一更新（批量）
        W2 += lr * h.T @ g / len(X)
        b2 += lr * g.mean(axis=0, keepdims=True)
        W1 += lr * X.T @ e / len(X)
        b1 += lr * e.mean(axis=0, keepdims=True)

    return W1, b1, W2, b2, loss_hist
''')

# 2.4 两种算法对比表
add_heading(doc, '2.4 两种算法机制对比', level=2)

cmp_data = [
    ('权重更新时机',   '每处理1个样本更新一次',     '遍历全部样本后更新一次'),
    ('每轮更新次数',   'N次（N=样本数=17）',        '1次'),
    ('梯度估计',       '单样本梯度（噪声大）',       '全量梯度均值（精确）'),
    ('损失曲线',       '波动较大',                   '平滑单调下降'),
    ('收敛行为',       '易跳出局部极小',             '更稳定但易陷局部极小'),
    ('适用场景',       '大数据集、在线学习',          '小数据集、离线批量训练'),
]

table3 = doc.add_table(rows=1, cols=3)
set_table_border(table3)
shade_row(table3.rows[0], 'D6E4F0')
for cell, txt in zip(table3.rows[0].cells, ['对比维度', '标准BP', '累积BP']):
    cell.text = txt
    cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(cell.paragraphs[0].runs[0], cn='黑体', en='Arial', size=10, bold=True)

for i, row_data in enumerate(cmp_data):
    row = table3.add_row()
    if i % 2 == 0:
        shade_row(row, 'F7FBFF')
    for j, (cell, val) in enumerate(zip(row.cells, row_data)):
        cell.text = val
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER if j == 0 else WD_ALIGN_PARAGRAPH.LEFT
        set_font(cell.paragraphs[0].runs[0], size=10,
                 bold=(j == 0))

doc.add_paragraph()


# ════════════════════════════════════════════════════════════
# 三、实验结果与分析
# ════════════════════════════════════════════════════════════
add_heading(doc, '三、实验结果与分析', level=1)

add_heading(doc, '3.1 实验设置', level=2)
setup_data = [
    ('隐藏层神经元数', '5'),
    ('学习率 η',       '0.1'),
    ('最大训练轮次',   '5000'),
    ('权重初始化',     '均匀分布 U(−0.5, 0.5)，随机种子=42'),
    ('激活函数',       'Sigmoid'),
    ('损失函数',       '均方误差（MSE）'),
]
table4 = doc.add_table(rows=1, cols=2)
set_table_border(table4)
shade_row(table4.rows[0], 'D6E4F0')
for cell, txt in zip(table4.rows[0].cells, ['参数', '设置值']):
    cell.text = txt
    cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(cell.paragraphs[0].runs[0], cn='黑体', en='Arial', size=10, bold=True)
for i, (k, v) in enumerate(setup_data):
    row = table4.add_row()
    if i % 2 == 0:
        shade_row(row, 'F7FBFF')
    row.cells[0].text = k
    row.cells[1].text = v
    for cell in row.cells:
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_font(cell.paragraphs[0].runs[0], size=10)
doc.add_paragraph()

add_heading(doc, '3.2 量化结果', level=2)
res_data = [
    ('最终MSE损失', '0.000220', '0.030252'),
    ('训练准确率',  '100.0%（17/17）', '94.1%（16/17）'),
    ('误分类样本',  '无',       '样本15（坏瓜误判为好瓜）'),
]
table5 = doc.add_table(rows=1, cols=3)
set_table_border(table5)
shade_row(table5.rows[0], 'D6E4F0')
for cell, txt in zip(table5.rows[0].cells, ['指标', '标准BP', '累积BP']):
    cell.text = txt
    cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(cell.paragraphs[0].runs[0], cn='黑体', en='Arial', size=10, bold=True)
for i, row_data in enumerate(res_data):
    row = table5.add_row()
    if i % 2 == 0:
        shade_row(row, 'F7FBFF')
    for cell, val in zip(row.cells, row_data):
        cell.text = val
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_font(cell.paragraphs[0].runs[0], size=10)
doc.add_paragraph()

add_heading(doc, '3.3 结果分析', level=2)
add_para(doc,
    '（1）收敛速度：标准BP每轮对17个样本各更新一次权重，有效更新次数远多于累积BP，'
    '因此在相同轮次下收敛更快，最终损失更低（0.000220 vs 0.030252）。',
    indent=True)
add_para(doc,
    '（2）训练精度：标准BP在5000轮后实现100%训练准确率；'
    '累积BP仍有1个样本（样本15）被误判，准确率94.1%。',
    indent=True)
add_para(doc,
    '（3）损失曲线特征：标准BP损失曲线存在一定波动（单样本梯度噪声）；'
    '累积BP曲线平滑单调下降，但下降速率较慢。',
    indent=True)
add_para(doc,
    '（4）过拟合风险：西瓜数据集仅17个样本，两种算法均直接在全量数据上训练而不划分验证集，'
    '均存在一定过拟合风险，结论仅反映训练集表现。',
    indent=True)

add_heading(doc, '3.4 可视化说明', level=2)
add_para(doc,
    '实验生成 bp_comparison.png，包含4张子图：',
    indent=True)
add_para(doc, '    ① 训练误差曲线（对数坐标）：直观呈现两种算法的收敛过程与速率差异；')
add_para(doc, '    ② 各样本预测概率：柱状图展示每个样本的输出概率，边框颜色区分真实标签；')
add_para(doc, '    ③ 收敛速度对比：以损失阈值为横轴，展示达到各精度所需轮次；')
add_para(doc, '    ④ 最终性能汇总：对准确率和最终MSE进行直观对比。')


# ════════════════════════════════════════════════════════════
# 四、结论
# ════════════════════════════════════════════════════════════
add_heading(doc, '四、结论', level=1)
add_para(doc,
    '在西瓜数据集3.0（17个样本）的实验中，标准BP算法（逐样本更新）的收敛速度和最终精度'
    '均优于累积BP算法（批量更新）。这主要因为：在小样本场景下，'
    '标准BP每轮有效更新次数（17次）远多于累积BP（1次），等效学习率更高。',
    indent=True)
add_para(doc,
    '然而，在样本量较大的任务中，累积BP的梯度估计更精确、更新更稳定，'
    '通常具有更好的泛化性能，且更易实现向量化加速。'
    '实际应用中，小批量随机梯度下降（Mini-batch SGD）是两者的折中方案，'
    '被广泛用于深度学习模型训练。',
    indent=True)


# ════════════════════════════════════════════════════════════
# 保存
# ════════════════════════════════════════════════════════════
out_path = 'BP算法实验报告_西瓜数据集3.0.docx'
doc.save(out_path)
print(f"报告已生成：{out_path}")
