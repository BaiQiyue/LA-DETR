import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体（如需中文显示）
plt.rcParams['font.family'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 数据准备
models = ['YOLOv5-L', 'YOLOv6-L', 'YOLOv7-L', 'YOLOv8-L', 'RT-DETR-R50', 'LA-DETR']
ap = [49.0, 52.8, 51.2, 52.9, 53.1, 54.4]          # AP值 (%)
fps = [54, 99, 55, 71, 108, 111]                    # FPS

x = np.arange(len(models))                          # 模型位置
width = 0.35                                         # 柱子宽度

# 创建图形和双y轴
fig, ax1 = plt.subplots(figsize=(10, 6))

# 左侧y轴 - AP柱状图
bars1 = ax1.bar(x - width/2, ap, width, label='AP (%)', color='steelblue', edgecolor='black')
ax1.set_xlabel('Model', fontsize=12)
ax1.set_ylabel('AP (%)', fontsize=12, color='steelblue')
ax1.tick_params(axis='y', labelcolor='steelblue')
ax1.set_xticks(x)
ax1.set_xticklabels(models, rotation=15, ha='right')
ax1.set_ylim(45, 58)                                 # 根据数据调整

# 右侧y轴 - FPS柱状图
ax2 = ax1.twinx()
bars2 = ax2.bar(x + width/2, fps, width, label='FPS', color='lightcoral', edgecolor='black')
ax2.set_ylabel('FPS', fontsize=12, color='lightcoral')
ax2.tick_params(axis='y', labelcolor='lightcoral')
ax2.set_ylim(0, 140)                                 # 根据数据调整

# 添加数值标签（可选）
for bar in bars1:
    height = bar.get_height()
    ax1.annotate(f'{height:.1f}', xy=(bar.get_x() + bar.get_width()/2, height),
                 xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)
for bar in bars2:
    height = bar.get_height()
    ax2.annotate(f'{height:.0f}', xy=(bar.get_x() + bar.get_width()/2, height),
                 xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)

# 添加图例（合并两个轴的图例）
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=10)

# 标题与网格
plt.title('Performance Comparison on COCO val2017', fontsize=14, fontweight='bold')
ax1.grid(axis='y', linestyle='--', alpha=0.7)

# 调整布局
plt.tight_layout()

# 保存图片
plt.savefig('model_comparison_ap_fps.png', dpi=300, bbox_inches='tight')
plt.show()