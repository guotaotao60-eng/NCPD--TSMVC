
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import torch
import numpy as np
import os
# 假设数据为以下变量
# Stre_cluster: 高维特征数据
# pred_final: 聚类或分类的标签
# self.datasets: 数据集名称
# v: 当前视图编号
# def Tsne_cluster(Stre_cluster,pred_final, datasets,v):
#     tsne = TSNE(n_components=2, random_state=42)
#     fea_tsne = tsne.fit_transform(Stre_cluster)

#     # 手动定义每个类别的颜色
#     num_classes = len(set(pred_final))  # 类别数量
#     custom_colors = [
#                         '#3cb371',  # 1
#                         '#90ee90',  # 2
#                         '#4682b4',  # 3
#                         '#FFA500',  # 4
#                         '#9370db',  # 5
#                         '#f08080',  # 6
#                         '#6495ed',  # 7
#                         '#FFC0CB',  # 8
#                         '#778899',  # 9
#                         '#ff7f50'  # 10
#                     ][:num_classes]  # 根据类别数量截取颜色

#     # 创建颜色映射字典
#     color_map = {label: custom_colors[i] for i, label in enumerate(sorted(set(pred_final)))}

#     # 调整图形大小和字体大小
#     plt.figure(figsize=(8, 6))  # 控制画布大小
#     for i in range(fea_tsne.shape[0]):
#         plt.text(
#             fea_tsne[i, 0], fea_tsne[i, 1], str(pred_final[i]),  # 标签作为文本
#             fontsize=10, ha='center', va='center',  # 字体大小和位置
#             color=color_map[pred_final[i]], weight='bold'  # 使用手动设置的颜色
#         )

#     # 设置坐标轴范围以避免文本超出显示范围
#     x_min, x_max = fea_tsne[:, 0].min(), fea_tsne[:, 0].max()
#     y_min, y_max = fea_tsne[:, 1].min(), fea_tsne[:, 1].max()
#     plt.xlim(x_min - 5, x_max + 5)  # 为坐标留出边距
#     plt.ylim(y_min - 5, y_max + 5)

#     # 隐藏坐标轴
#     plt.axis('on')

#     # 保存图像
#     plt.tight_layout()  # 自动调整布局以防止元素重叠
#     plt.savefig(f"{str(datasets)}_v={str(v)}.pdf", format='pdf', bbox_inches='tight')
#     plt.show()
def Tsne_cluster(sample_features, sample_labels, prototype_features, prototype_labels, datasets, v):
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    import torch
    import numpy as np
    import os

    save_dir = "/home/msia110/GTT/TSMVC_code_ready_sence3/更改后"
    os.makedirs(save_dir, exist_ok=True)

    # 确保都在 CPU
    sample_features = sample_features.cpu()
    prototype_features = prototype_features.cpu()
    sample_labels = sample_labels.cpu()
    prototype_labels = prototype_labels.cpu()

    # 合并所有特征用于 t-SNE
    all_features = torch.cat([sample_features, prototype_features], dim=0).numpy()
    all_labels = torch.cat([sample_labels, prototype_labels], dim=0).numpy()

    # TSNE 降维
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
    fea_tsne = tsne.fit_transform(all_features)

    # 15个类别颜色（你可以替换成你喜欢的颜色列表）
    color_list = [
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
        '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
        '#393b79', '#637939', '#8c6d31', '#843c39', '#7b4173'
    ]
    assert len(color_list) >= 15, "颜色列表要至少包含15种颜色"

    color_map = {label: color_list[i] for i, label in enumerate(sorted(set(all_labels.tolist())))}

    plt.figure(figsize=(8, 6))

    # 绘制样本特征点，用点标记
    sample_num = sample_features.size(0)
    for i in range(sample_num):
        label = int(sample_labels[i].item())
        x, y = fea_tsne[i, 0], fea_tsne[i, 1]
        plt.scatter(x, y, marker='.', color=color_map[label], alpha=0.6, label=None)

    # 绘制原型特征点，用五角星标记
    proto_start_idx = sample_num
    proto_num = prototype_features.size(0)
    for i in range(proto_start_idx, proto_start_idx + proto_num):
        label = int(prototype_labels[i - proto_start_idx].item())
        x, y = fea_tsne[i, 0], fea_tsne[i, 1]
        plt.scatter(x, y, marker='*', s=150, color=color_map[label], edgecolor='black', label=None)

    plt.xlim(fea_tsne[:, 0].min() - 5, fea_tsne[:, 0].max() + 5)
    plt.ylim(fea_tsne[:, 1].min() - 5, fea_tsne[:, 1].max() + 5)
    plt.axis('off')
    plt.tight_layout()

    save_path = os.path.join(save_dir, f"{datasets}_v={v}.png")
    plt.savefig(save_path, format='png', bbox_inches='tight')
    plt.close()

    print(f"[✔] t-SNE visualization saved to: {save_path}")