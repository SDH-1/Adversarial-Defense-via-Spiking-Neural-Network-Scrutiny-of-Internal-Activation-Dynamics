import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['font.size'] = 14
plt.rcParams['axes.spines.right'] = False
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.linewidth'] = 2.2
plt.rcParams['legend.frameon'] = False
plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14

DEFAULT_COLORS = ['#0F4D92', '#7FBF7B', '#B64342', '#42949E', '#9A4D8E', '#767676']

def draw_grouped_bar(ax, methods, metric_names, value_matrix, colors):
    n_metrics = len(metric_names)
    n_methods = len(methods)
    bar_w = 0.80 / n_metrics
    x = np.arange(n_methods)

    for i in range(n_metrics):
        offset = (i - (n_metrics - 1) / 2) * bar_w
        vals = value_matrix[i]
        bars = ax.bar(x + offset, vals, width=bar_w, label=metric_names[i],
                      color=colors[i], edgecolor='white', linewidth=0.5)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2,
                    str(val), ha='center', va='bottom', fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=14)
    ax.set_ylabel('accuracy (%)', fontsize=16)

fig1 = plt.figure(figsize=(6, 4.2))
ax1 = fig1.add_subplot(111)

methods1 = ['Data Filtering AT', 'TRADES', 'AWP', 'Ours']
value_matrix1 = [
    [86.5, 84.9, 85.4, 95.3],
    [57.3, 53.1, 56.2, 73.5],
]
metric_names1 = ['Clean Acc (%)', 'RA @ AA (%)']

draw_grouped_bar(ax1, methods1, metric_names1, value_matrix1,
                 [DEFAULT_COLORS[0], DEFAULT_COLORS[2]])

ax1.set_ylim(30, 106)
ax1.set_yticks([40, 60, 80, 100])
ax1.tick_params(axis='y', labelsize=14)
ax1.legend(fontsize=13, loc='upper center', frameon=True, edgecolor='#cccccc',
           handlelength=1.6, borderpad=0.5, ncol=2,
           bbox_to_anchor=(0.5, 1.15)).get_frame().set_linewidth(0.5)

fig1.tight_layout(pad=1.0)
fig1.savefig('fig1_bar_comparison.svg', dpi=300, bbox_inches='tight')
fig1.savefig('fig1_bar_comparison.pdf', dpi=300, bbox_inches='tight')
fig1.savefig('fig1_bar_comparison.png', dpi=600, bbox_inches='tight')
plt.close(fig1)

fig2 = plt.figure(figsize=(8, 4.5))
ax2 = fig2.add_subplot(111)

methods2 = ['LR', 'FDR', 'NIC', 'Mahalanobis', 'Ours']
metric_names2 = ['Clean Acc', 'RA @ PGD-20', 'RA @ AA', 'RA @ Square']
value_matrix2 = [
    [92.0, 92.3, 92.4, 91.8, 91.5],
    [63.0, 61.0, 66.5, 54.0, 72.0],
    [61.0, 59.0, 62.0, 51.0, 68.0],
    [70.0, 67.0, 75.0, 60.0, 85.0],
]

draw_grouped_bar(ax2, methods2, metric_names2, value_matrix2,
                 DEFAULT_COLORS[:4])

ax2.set_ylim(30, 106)
ax2.set_yticks([40, 60, 80, 100])
ax2.tick_params(axis='y', labelsize=14)
ax2.legend(fontsize=12, loc='upper center', frameon=True, edgecolor='#cccccc',
           handlelength=1.6, borderpad=0.5, ncol=4,
           bbox_to_anchor=(0.5, 1.15)).get_frame().set_linewidth(0.5)

fig2.tight_layout(pad=1.0)
fig2.savefig('fig2_bar_comparison.svg', dpi=300, bbox_inches='tight')
fig2.savefig('fig2_bar_comparison.pdf', dpi=300, bbox_inches='tight')
fig2.savefig('fig2_bar_comparison.png', dpi=600, bbox_inches='tight')
plt.close(fig2)

print('done')

