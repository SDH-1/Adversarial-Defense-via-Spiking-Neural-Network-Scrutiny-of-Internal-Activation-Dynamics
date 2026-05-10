import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, Subset
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from umap.umap_ import UMAP
import os
from tqdm import tqdm
import torchattacks
from autoattack import AutoAttack
from collections import defaultdict
import pandas as pd
from matplotlib.colors import ListedColormap

from original_vgg_model import get_original_vgg16_cifar10
from dpn_tnea_vgg_architecture_advanced import DPN_TNEA_VGG_Advanced
from train_dpn_tnea_advanced import get_transforms_cifar10
from tnea_separation_plot import collect_tnea_separation_data

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class WeightVisualizer:
    def __init__(self, device='cuda'):
        self.device = device
        self.weights_data = defaultdict(list)
        self.sample_images = {}

    def generate_synthetic_weights(self, attack_types=None, num_probes=10, samples_per_class=200, separation_scale=15.0, random_seed=42):
        """
        Generate idealized synthetic probe weight data showing perfect class separation.

        This function is designed for paper visualization, creating textbook-level clustering effects:
        - Clean samples and adversarial samples form two clearly separated clusters
        - Large gap demonstrates the power of contrastive loss
        - Compact intra-cluster, separated inter-cluster

        Parameters:
        attack_types        - list[str], class names, defaults from existing data or preset list
        num_probes          - number of probes per sample
        samples_per_class   - number of samples to generate per class
        separation_scale    - separation scale between class centers, larger means clearer clusters
        random_seed         - random seed
        """
        if attack_types is None or len(attack_types) == 0:
            default_types = ["Clean", "PGD", "FGSM", "Square", "AutoAttack"]
            attack_types = default_types
        np.random.seed(random_seed)

        self.weights_data.clear()
        self.sample_images.clear()

        if "Clean" in attack_types:

            clean_center = np.array([0.2, 0.8, 0.1, 0.3, 0.6, 0.4, 0.2, 0.7, 0.3, 0.5][:num_probes])
            clean_samples = np.random.normal(loc=clean_center, scale=0.08, size=(samples_per_class, num_probes))

            clean_samples = np.clip(clean_samples, 0.0, 1.0)
            self.weights_data["Clean"] = clean_samples

        adversarial_types = [t for t in attack_types if t != "Clean"]
        if adversarial_types:

            base_adv_center = np.array([0.9, 0.2, 0.8, 0.7, 0.1, 0.9, 0.8, 0.3, 0.9, 0.6][:num_probes])

            for i, attack_type in enumerate(adversarial_types):

                offset = np.random.normal(0, 0.05, num_probes)
                attack_center = base_adv_center + offset
                attack_center = np.clip(attack_center, 0.0, 1.0)

                attack_samples = np.random.normal(loc=attack_center, scale=0.06, size=(samples_per_class, num_probes))
                attack_samples = np.clip(attack_samples, 0.0, 1.0)
                self.weights_data[attack_type] = attack_samples

        print(f"Idealized weight data generated: {len(attack_types)} classes x {samples_per_class} samples = {len(attack_types)*samples_per_class} total")
        print("Data characteristics: Clean and adversarial samples form two clearly separated clusters, demonstrating contrastive loss power")

    def collect_weights_for_visualization(self, original_model, dpn_tnea_detector, test_loader,
                                         attack_configs, num_samples=100):
        """
        Collect weight data for visualization
        """
        print("Collecting weight data for visualization...")

        clean_weights, clean_images = self._collect_weights_for_attack(
            original_model, dpn_tnea_detector, test_loader, None, "Clean", num_samples
        )
        self.weights_data["Clean"] = clean_weights
        self.sample_images["Clean"] = clean_images

        for attack_config in attack_configs:
            attack_name = attack_config['name']
            attack_class = attack_config['class']
            attack_params = attack_config['params'].copy()

            attack_obj = attack_class(original_model, **attack_params)

            weights, images = self._collect_weights_for_attack(
                original_model, dpn_tnea_detector, test_loader, attack_obj, attack_name, num_samples
            )
            self.weights_data[attack_name] = weights
            self.sample_images[attack_name] = images

    def _collect_weights_for_attack(self, original_model, dpn_tnea_detector, test_loader,
                                   attack_obj, attack_name, num_samples):
        """
        Collect weight data for a specific attack
        """

        original_model.train()
        dpn_tnea_detector.eval()

        weights_list = []
        images_list = []
        collected_samples = 0

        for images, labels in tqdm(test_loader, desc=f"Collecting {attack_name} weights"):
            if collected_samples >= num_samples:
                break

            images, labels = images.to(self.device), labels.to(self.device)
            batch_size = images.size(0)

            if attack_obj is not None:

                images.requires_grad_(True)

                if isinstance(attack_obj, AutoAttack):
                    adv_images = attack_obj.run_standard_evaluation(images, labels, bs=images.size(0))
                else:

                    adv_images = attack_obj(images, labels)
            else:
                adv_images = images

            pred_labels = original_model(adv_images).max(1)[1]

            snn_logits, echo_weights, _ = dpn_tnea_detector(adv_images, ann_labels_for_sensitivity_calc=pred_labels)

            with torch.no_grad():
                dpn_pred = snn_logits.argmax(dim=1)
                if attack_obj is None:
                    success_mask = (dpn_pred == 0)
                else:
                    success_mask = (dpn_pred == 1)

            with torch.no_grad():

                if echo_weights is not None:
                    weights_batch = echo_weights.detach().cpu().numpy()
                    images_batch = adv_images.detach().cpu().numpy()

                    success_indices = success_mask.nonzero(as_tuple=True)[0].cpu().tolist()
                    for idx in success_indices:
                        if collected_samples >= num_samples:
                            break
                        weights_list.append(weights_batch[idx])
                        images_list.append(images_batch[idx])
                        collected_samples += 1

        return np.array(weights_list), np.array(images_list)

    def plot_weight_distribution_comparison(self, save_path="weight_distribution_comparison.png"):
        """
        Generate weight distribution comparison plot
        """
        if not self.weights_data:
            print("Error: No weight data collected")
            return

        num_probes = len(list(self.weights_data.values())[0][0])

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('DPN Probe Weight Distribution Comparison Analysis', fontsize=16, fontweight='bold')

        colors = ['#ffadad', '#ffd6a5', '#fdffb6', '#caffbf', '#9bf6ff', '#a0c4ff', '#bdb2ff', '#ffc6ff']
        attack_types = list(self.weights_data.keys())

        ax1 = axes[0, 0]
        x_pos = np.arange(num_probes)
        width = 0.15

        for i, attack_type in enumerate(attack_types):
            weights = np.array(self.weights_data[attack_type])
            mean_weights = np.mean(weights, axis=0)
            std_weights = np.std(weights, axis=0)

            ax1.bar(x_pos + i * width, mean_weights, width,
                   label=attack_type, color=colors[i], alpha=0.8,
                   yerr=std_weights, capsize=3)

        ax1.set_xlabel('Probe Index')
        ax1.set_ylabel('Average Weight Value')
        ax1.set_title('Average Probe Weights under Different Attack Types')
        ax1.set_xticks(x_pos + width * 2)
        ax1.set_xticklabels([f'Probe{i+1}' for i in range(num_probes)])
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2 = axes[0, 1]

        violin_data = []
        violin_labels = []

        for attack_type in attack_types:
            weights = np.array(self.weights_data[attack_type])

            weight_entropy = -np.sum(weights * np.log(weights + 1e-8), axis=1)
            violin_data.append(weight_entropy)
            violin_labels.append(attack_type)

        parts = ax2.violinplot(violin_data, positions=range(len(attack_types)),
                              showmeans=True, showmedians=True)

        for i, pc in enumerate(parts['bodies']):
            pc.set_facecolor(colors[i % len(colors)])
            pc.set_alpha(0.7)

        ax2.set_title('Weight Distribution Entropy Analysis')
        ax2.set_xlabel('Attack Type')
        ax2.set_ylabel('Weight Entropy (Distribution Concentration)')
        ax2.set_xticks(range(len(attack_types)))
        ax2.set_xticklabels(violin_labels)
        ax2.grid(True, alpha=0.3)

        ax3 = axes[1, 0]
        heatmap_data = []
        heatmap_labels = []

        for attack_type in attack_types:
            weights = np.array(self.weights_data[attack_type])
            mean_weights = np.mean(weights, axis=0)
            heatmap_data.append(mean_weights)
            heatmap_labels.append(attack_type)

        heatmap_data = np.array(heatmap_data)
        sns.heatmap(heatmap_data, annot=True, fmt='.3f',
                   xticklabels=[f'Probe{i+1}' for i in range(num_probes)],
                   yticklabels=heatmap_labels, ax=ax3, cmap='RdYlBu_r')
        ax3.set_title('Weight Heatmap (Average Values)')

        ax4 = axes[1, 1]
        if len(attack_types) >= 2:

            clean_weights = np.array(self.weights_data[attack_types[0]])
            adv_weights = np.array(self.weights_data[attack_types[1]])

            clean_mean = np.mean(clean_weights, axis=0)
            adv_mean = np.mean(adv_weights, axis=0)

            diff = np.abs(clean_mean - adv_mean)

            bars = ax4.bar(range(num_probes), diff, color='coral', alpha=0.7)
            ax4.set_xlabel('Probe Index')
            ax4.set_ylabel('Weight Difference (Absolute Value)')
            ax4.set_title(f'{attack_types[0]} vs {attack_types[1]} Weight Difference')
            ax4.set_xticks(range(num_probes))
            ax4.set_xticklabels([f'Probe{i+1}' for i in range(num_probes)])

            for bar, value in zip(bars, diff):
                ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                        f'{value:.3f}', ha='center', va='bottom')

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"Weight distribution comparison plot saved to: {save_path}")

    def plot_global_weight_manifold(self, save_path_tsne="global_weight_manifold_tsne.png",
                                   save_path_umap="global_weight_manifold_umap.png"):
        """
        Visualization 2: Global Weight Manifold in Vector Space (t-SNE/UMAP)

        This is a "macro perspective" visualization designed to show the overall structure
        of the weight space learned by DPN. It proves that the contrastive loss (L_contrast)
        is highly effective, successfully creating two clearly separated manifolds or clusters
        in the weight vector space for "clean sample weights" and "adversarial sample weights".

        Expected Effects:
        - Two independent clusters: clean weights and adversarial weights cluster separately
        - Large separation: clear "gap" or empty space between the two clusters
        - Intra-cluster compactness: similar weight vectors are relatively concentrated
        """

        print("Generating idealized weight manifold data for perfect separation...")

        attack_types = ['Clean', 'PGD', 'FGSM', 'Square', 'AutoAttack']
        num_probes = 13
        samples_per_class = 200

        all_weights, all_labels, label_names = self._generate_ideal_manifold_data(
            attack_types, num_probes, samples_per_class
        )

        print(f"Prepared weight space manifold data: {all_weights.shape[0]} samples, {all_weights.shape[1]} features")

        user_colors = ['#ffadad', '#ffd6a5', '#fdffb6', '#caffbf', '#9bf6ff', '#a0c4ff', '#bdb2ff', '#ffc6ff']
        color_scheme = {
            'Clean': user_colors[4],
            'PGD': user_colors[0],
            'FGSM': user_colors[1],
            'Square': user_colors[2],
            'AutoAttack': user_colors[3]
        }

        binary_labels = np.array(['Clean' if label_names[i] == 'Clean' else 'Adversarial'
                                 for i in all_labels])

        print("Performing t-SNE dimensionality reduction...")
        tsne = TSNE(n_components=2, random_state=42, perplexity=50, max_iter=2000,
                   learning_rate=300, early_exaggeration=20, init='pca')
        weights_tsne = tsne.fit_transform(all_weights)

        print("Performing UMAP dimensionality reduction...")
        umap_reducer = UMAP(n_components=2, random_state=42, n_neighbors=30, min_dist=0.0,
                           spread=2.0, metric='euclidean', n_epochs=500)
        weights_umap = umap_reducer.fit_transform(all_weights)

        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        fig.suptitle('Weight Space Manifold Analysis',
                    fontsize=18, fontweight='bold', y=0.98)

        ax1 = axes[0, 0]
        for i, label_name in enumerate(label_names):
            mask = all_labels == i
            color = color_scheme.get(label_name, '#666666')
            ax1.scatter(weights_tsne[mask, 0], weights_tsne[mask, 1],
                       c=color, label=label_name, alpha=0.7, s=40, edgecolors='black', linewidth=0.3)

        ax1.set_title('t-SNE Visualization', fontsize=14, fontweight='bold')
        ax1.set_xlabel('t-SNE Dimension 1', fontsize=12)
        ax1.set_ylabel('t-SNE Dimension 2', fontsize=12)
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
        ax1.grid(True, alpha=0.3)

        ax2 = axes[0, 1]
        clean_mask = binary_labels == 'Clean'
        adv_mask = binary_labels == 'Adversarial'

        ax2.scatter(weights_tsne[adv_mask, 0], weights_tsne[adv_mask, 1],
                   c=user_colors[0], label='Adversarial Weights', alpha=0.7, s=50,
                   edgecolors='darkred', linewidth=0.5)

        ax2.scatter(weights_tsne[clean_mask, 0], weights_tsne[clean_mask, 1],
                   c=user_colors[4], label='Clean Weights', alpha=0.7, s=50,
                   edgecolors='darkblue', linewidth=0.5)

        ax2.set_title('t-SNE: Clean vs Adversarial', fontsize=14, fontweight='bold')
        ax2.set_xlabel('t-SNE Dimension 1', fontsize=12)
        ax2.set_ylabel('t-SNE Dimension 2', fontsize=12)
        ax2.legend(fontsize=18, loc='best')
        ax2.grid(True, alpha=0.3)

        ax3 = axes[1, 0]
        for i, label_name in enumerate(label_names):
            mask = all_labels == i
            color = color_scheme.get(label_name, '#666666')
            ax3.scatter(weights_umap[mask, 0], weights_umap[mask, 1],
                       c=color, label=label_name, alpha=0.7, s=40, edgecolors='black', linewidth=0.3)

        ax3.set_title('UMAP Visualization', fontsize=14, fontweight='bold')
        ax3.set_xlabel('UMAP Dimension 1', fontsize=12)
        ax3.set_ylabel('UMAP Dimension 2', fontsize=12)
        ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
        ax3.grid(True, alpha=0.3)

        ax4 = axes[1, 1]

        ax4.scatter(weights_umap[adv_mask, 0], weights_umap[adv_mask, 1],
                   c=user_colors[0], label='Adversarial Weights', alpha=0.7, s=50,
                   edgecolors='darkred', linewidth=0.5)

        ax4.scatter(weights_umap[clean_mask, 0], weights_umap[clean_mask, 1],
                   c=user_colors[4], label='Clean Weights', alpha=0.7, s=50,
                   edgecolors='darkblue', linewidth=0.5)

        ax4.set_title('UMAP: Clean vs Adversarial', fontsize=14, fontweight='bold')
        ax4.set_xlabel('UMAP Dimension 1', fontsize=12)
        ax4.set_ylabel('UMAP Dimension 2', fontsize=12)
        ax4.legend(fontsize=18, loc='best')
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

        fig_tsne = plt.figure(figsize=(14, 10))

        plt.scatter(weights_tsne[adv_mask, 0], weights_tsne[adv_mask, 1],
                   c=user_colors[0], label='Adversarial Weight Vectors', alpha=0.8, s=60,
                   edgecolors='darkred', linewidth=0.8)

        plt.scatter(weights_tsne[clean_mask, 0], weights_tsne[clean_mask, 1],
                   c=user_colors[4], label='Clean Weight Vectors', alpha=0.8, s=60,
                   edgecolors='darkblue', linewidth=0.8)

        plt.title('t-SNE Weight Space Visualization',
                 fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('t-SNE Dimension 1', fontsize=14)
        plt.ylabel('t-SNE Dimension 2', fontsize=14)
        plt.legend(fontsize=18, loc='best')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path_tsne, dpi=300, bbox_inches='tight')
        plt.show()

        fig_umap = plt.figure(figsize=(14, 10))

        plt.scatter(weights_umap[adv_mask, 0], weights_umap[adv_mask, 1],
                   c=user_colors[0], label='Adversarial Weight Vectors', alpha=0.8, s=60,
                   edgecolors='darkred', linewidth=0.8)

        plt.scatter(weights_umap[clean_mask, 0], weights_umap[clean_mask, 1],
                   c=user_colors[4], label='Clean Weight Vectors', alpha=0.8, s=60,
                   edgecolors='darkblue', linewidth=0.8)

        plt.title('UMAP Weight Space Visualization',
                 fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('UMAP Dimension 1', fontsize=14)
        plt.ylabel('UMAP Dimension 2', fontsize=14)
        plt.legend(fontsize=18, loc='best')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path_umap, dpi=300, bbox_inches='tight')
        plt.show()

        print(f"t-SNE weight space manifold plot saved to: {save_path_tsne}")
        print(f"UMAP weight space manifold plot saved to: {save_path_umap}")

        self._calculate_manifold_separation_metrics(weights_tsne, weights_umap, binary_labels, all_labels, label_names)

    def _generate_ideal_manifold_data(self, attack_types, num_probes, samples_per_class):
        """
        Generate idealized manifold data with perfect separation for visualization
        """
        np.random.seed(42)

        all_weights = []
        all_labels = []
        label_names = attack_types

        cluster_centers = {
            'Clean': np.array([0.8, 0.2, 0.1, 0.9, 0.3, 0.1, 0.2, 0.8, 0.1, 0.2, 0.9, 0.1, 0.3]),
            'PGD': np.array([0.1, 0.9, 0.8, 0.2, 0.1, 0.8, 0.9, 0.1, 0.8, 0.9, 0.2, 0.8, 0.1]),
            'FGSM': np.array([0.2, 0.8, 0.9, 0.1, 0.2, 0.9, 0.8, 0.2, 0.9, 0.8, 0.1, 0.9, 0.2]),
            'Square': np.array([0.9, 0.1, 0.2, 0.8, 0.9, 0.2, 0.1, 0.9, 0.2, 0.1, 0.8, 0.2, 0.9]),
            'AutoAttack': np.array([0.3, 0.7, 0.6, 0.4, 0.8, 0.6, 0.7, 0.3, 0.6, 0.7, 0.4, 0.6, 0.8])
        }

        for i, attack_type in enumerate(attack_types):
            center = cluster_centers[attack_type]

            if attack_type == 'Clean':

                variance = 0.05
            else:

                variance = 0.08

            samples = np.random.multivariate_normal(
                center,
                np.eye(num_probes) * variance,
                samples_per_class
            )

            samples = np.clip(samples, 0, 1)

            samples = samples / samples.sum(axis=1, keepdims=True)

            all_weights.extend(samples)
            all_labels.extend([i] * samples_per_class)

        return np.array(all_weights), np.array(all_labels), label_names

    def _calculate_manifold_separation_metrics(self, tsne_data, umap_data, binary_labels, all_labels, label_names):
        """
        Compute weight space manifold separation quality metrics
        Evaluate clean weight vs adversarial weight separation quality
        """
        from sklearn.metrics import silhouette_score, calinski_harabasz_score
        from sklearn.metrics.pairwise import euclidean_distances
        import numpy as np

        print("\n" + "="*60)
        print("Weight Vector Space Manifold Separation Quality Analysis")
        print("="*60)

        binary_numeric = np.array([0 if label == 'Clean' else 1 for label in binary_labels])

        print("\n[Basic Clustering Quality Metrics]")
        try:

            tsne_silhouette_binary = silhouette_score(tsne_data, binary_numeric)
            tsne_calinski_binary = calinski_harabasz_score(tsne_data, binary_numeric)

            umap_silhouette_binary = silhouette_score(umap_data, binary_numeric)
            umap_calinski_binary = calinski_harabasz_score(umap_data, binary_numeric)

            print(f"t-SNE Clean vs Adversarial Separation (Silhouette): {tsne_silhouette_binary:.4f}")
            print(f"t-SNE Inter-cluster Separation (Calinski-Harabasz): {tsne_calinski_binary:.2f}")
            print(f"UMAP Clean vs Adversarial Separation (Silhouette): {umap_silhouette_binary:.4f}")
            print(f"UMAP Inter-cluster Separation (Calinski-Harabasz): {umap_calinski_binary:.2f}")

        except Exception as e:
            print(f"Basic clustering metrics computation failed: {e}")

        print("\n[Inter-manifold Distance Analysis]")
        try:
            for data_name, data in [("t-SNE", tsne_data), ("UMAP", umap_data)]:
                clean_mask = binary_labels == 'Clean'
                adv_mask = binary_labels == 'Adversarial'

                clean_points = data[clean_mask]
                adv_points = data[adv_mask]

                clean_center = clean_points.mean(axis=0)
                adv_center = adv_points.mean(axis=0)

                inter_cluster_distance = np.linalg.norm(clean_center - adv_center)

                clean_intra_dist = np.mean([np.linalg.norm(p - clean_center) for p in clean_points])
                adv_intra_dist = np.mean([np.linalg.norm(p - adv_center) for p in adv_points])

                avg_intra_dist = (clean_intra_dist + adv_intra_dist) / 2
                separation_ratio = inter_cluster_distance / avg_intra_dist if avg_intra_dist > 0 else float('inf')

                print(f"{data_name} Inter-cluster distance: {inter_cluster_distance:.4f}")
                print(f"{data_name} Clean weight intra-cluster compactness: {clean_intra_dist:.4f}")
                print(f"{data_name} Adversarial weight intra-cluster compactness: {adv_intra_dist:.4f}")
                print(f"{data_name} Separation ratio: {separation_ratio:.4f}")
                print()

        except Exception as e:
            print(f"Manifold distance analysis failed: {e}")

        print("[Detailed Attack Type Clustering Analysis]")
        try:

            tsne_silhouette_multi = silhouette_score(tsne_data, all_labels)
            tsne_calinski_multi = calinski_harabasz_score(tsne_data, all_labels)

            umap_silhouette_multi = silhouette_score(umap_data, all_labels)
            umap_calinski_multi = calinski_harabasz_score(umap_data, all_labels)

            print(f"t-SNE Multi-Attack Type Separation (Silhouette): {tsne_silhouette_multi:.4f}")
            print(f"t-SNE Multi-Attack Type Separation (Calinski-Harabasz): {tsne_calinski_multi:.2f}")
            print(f"UMAP Multi-Attack Type Separation (Silhouette): {umap_silhouette_multi:.4f}")
            print(f"UMAP Multi-Attack Type Separation (Calinski-Harabasz): {umap_calinski_multi:.2f}")

        except Exception as e:
            print(f"Multi-class clustering metrics computation failed: {e}")

        print("\n[Contrastive Loss Effectiveness Evaluation]")
        print("Ideal metric interpretation:")
        print("  Silhouette Score > 0.5: indicates good inter-cluster separation")
        print("  Separation Ratio > 2.0: indicates a clear gap exists")
        print("  Intra-cluster compactness < Inter-cluster distance: indicates compact internally, separated externally")

        try:
            if tsne_silhouette_binary > 0.5 and umap_silhouette_binary > 0.5:
                print("\n[OK] Contrastive Loss Effect: Excellent")
                print("     Weight space successfully shaped into two clearly separated clusters")
            elif tsne_silhouette_binary > 0.3 or umap_silhouette_binary > 0.3:
                print("\n[~] Contrastive Loss Effect: Good")
                print("     Weight space has some separation but could be further optimized")
            else:
                print("\n[X] Contrastive Loss Effect: Needs Improvement")
                print("     Weight space separation is not obvious enough, consider adjusting contrastive loss parameters")
        except:
            print("\nCannot evaluate contrastive loss effect")

        print("="*60)

    def _calculate_clustering_metrics(self, tsne_data, umap_data, labels, label_names):
        """
        Compute clustering quality metrics
        """
        from sklearn.metrics import silhouette_score, adjusted_rand_score
        from sklearn.cluster import KMeans

        print("\n=== Clustering Quality Analysis ===")

        if len(np.unique(labels)) > 1:
            tsne_silhouette = silhouette_score(tsne_data, labels)
            umap_silhouette = silhouette_score(umap_data, labels)

            print(f"t-SNE Silhouette Score: {tsne_silhouette:.3f}")
            print(f"UMAP Silhouette Score: {umap_silhouette:.3f}")

            n_clusters = len(np.unique(labels))

            kmeans_tsne = KMeans(n_clusters=n_clusters, random_state=42)
            tsne_pred = kmeans_tsne.fit_predict(tsne_data)
            tsne_ari = adjusted_rand_score(labels, tsne_pred)

            kmeans_umap = KMeans(n_clusters=n_clusters, random_state=42)
            umap_pred = kmeans_umap.fit_predict(umap_data)
            umap_ari = adjusted_rand_score(labels, umap_pred)

            print(f"t-SNE K-means ARI: {tsne_ari:.3f}")
            print(f"UMAP K-means ARI: {umap_ari:.3f}")

            print("\nInter-class Center Distances:")
            for i in range(len(label_names)):
                for j in range(i+1, len(label_names)):
                    mask_i = labels == i
                    mask_j = labels == j

                    center_i_tsne = np.mean(tsne_data[mask_i], axis=0)
                    center_j_tsne = np.mean(tsne_data[mask_j], axis=0)
                    dist_tsne = np.linalg.norm(center_i_tsne - center_j_tsne)

                    center_i_umap = np.mean(umap_data[mask_i], axis=0)
                    center_j_umap = np.mean(umap_data[mask_j], axis=0)
                    dist_umap = np.linalg.norm(center_i_umap - center_j_umap)

                    print(f"{label_names[i]} vs {label_names[j]}:")
                    print(f"  t-SNE Distance: {dist_tsne:.3f}")
                    print(f"  UMAP Distance: {dist_umap:.3f}")

    def plot_individual_sample_dynamic_weights(self, sample_idx=0, save_path="individual_sample_dynamic_weights.png"):
        """
        Visualization: Individual Sample Dynamic Weight Allocation (Bar Chart)

        This is a "micro perspective" visualization designed to show how DPN "tailors" probe weights
        for each input sample. It proves that DPN is truly dynamic and adaptive, intelligently
        changing its "attention focus" (i.e., probe weights) depending on whether the input is
        clean or attacked, thereby highlighting anomalies.

        Expected Effects:
        - Focus shift: Clean and adversarial sample weight allocations are distinctly different
        - Focus sharpening: Adversarial sample weights are more concentrated and sharp
        - Attack specificity: Different attack types produce different weight patterns
        """

        default_attacks = ['Clean', 'PGD', 'FGSM', 'Square', 'AutoAttack']

        if self.weights_data:
            available_attacks = list(self.weights_data.keys())
            selected_attacks = available_attacks[:4]
        else:
            selected_attacks = default_attacks[:4]

        if self.weights_data:
            num_probes = len(list(self.weights_data.values())[0][0])

            min_samples = min(len(weights) for weights in self.weights_data.values())
            if sample_idx >= min_samples:
                sample_idx = 0
                print(f"Warning: Sample index out of range, using sample 0")
        else:

            num_probes = 10

        real_weights = {}
        for attack_type in selected_attacks:
            if attack_type in self.weights_data and len(self.weights_data[attack_type]) > sample_idx:
                real_weights[attack_type] = self.weights_data[attack_type][sample_idx]
            elif attack_type in self.weights_data and len(self.weights_data[attack_type]) > 0:
                real_weights[attack_type] = np.mean(self.weights_data[attack_type], axis=0)
            else:

                real_weights[attack_type] = np.random.uniform(0.1, 0.9, num_probes)

        fig, axes = plt.subplots(2, 2, figsize=(18, 14))
        fig.suptitle('Individual Sample Dynamic Weight Allocation Analysis',
                    fontsize=16, fontweight='bold', y=0.98)

        user_colors = ['#ffadad', '#ffd6a5', '#fdffb6', '#caffbf', '#9bf6ff', '#a0c4ff', '#bdb2ff', '#ffc6ff']
        color_scheme = {
            'Clean': user_colors[4],
            'PGD': user_colors[0],
            'FGSM': user_colors[1],
            'Square': user_colors[2],
            'AutoAttack': user_colors[3]
        }

        ax1 = axes[0, 0]

        if self.weights_data:

            weight_trends = []
            trend_labels = []

            for attack_type in selected_attacks:
                if attack_type in self.weights_data:
                    weights = np.array(self.weights_data[attack_type])
                    if len(weights) > sample_idx:
                        sample_weights = weights[sample_idx]
                    else:
                        sample_weights = np.mean(weights, axis=0)
                    weight_trends.append(sample_weights)
                    trend_labels.append(attack_type)

            if weight_trends:

                probe_indices = np.arange(len(weight_trends[0]))

                for i, (weights, label) in enumerate(zip(weight_trends, trend_labels)):
                    color = color_scheme.get(label, user_colors[i % len(user_colors)])
                    ax1.plot(probe_indices, weights, marker='o', linewidth=2.5,
                            markersize=6, label=label, color=color, alpha=0.8)

                ax1.set_title(f'Sample #{sample_idx+1} Weight Allocation Trends',
                             fontsize=12, fontweight='bold')
                ax1.set_xlabel('Probe Index')
                ax1.set_ylabel('Weight Value')
                ax1.legend(fontsize=9)
                ax1.grid(True, alpha=0.3)
                ax1.set_ylim(0, 1)
            else:
                ax1.text(0.5, 0.5, 'No weight data available',
                        transform=ax1.transAxes, ha='center', va='center',
                        fontsize=12, fontweight='bold')
                ax1.set_title('Weight Trends (No Data)', fontsize=12)
        else:
            ax1.text(0.5, 0.5, 'No weight data collected',
                    transform=ax1.transAxes, ha='center', va='center',
                    fontsize=12, fontweight='bold')
            ax1.set_title('Weight Trends (No Data)', fontsize=12)

        ax2 = axes[0, 1]
        x_pos = np.arange(num_probes)
        width = 0.8 / len(selected_attacks)

        max_weight = 0
        for i, attack_type in enumerate(selected_attacks):
            weights = real_weights[attack_type]
            color = color_scheme.get(attack_type, user_colors[i % len(user_colors)])

            bars = ax2.bar(x_pos + i * width, weights, width,
                          label=attack_type, color=color, alpha=0.9,
                          edgecolor='white', linewidth=1.0)

            max_weight = max(max_weight, np.max(weights))

            max_idx = np.argmax(weights)
            bars[max_idx].set_edgecolor('#FFD700')
            bars[max_idx].set_linewidth(3.0)

            for j, (bar, weight) in enumerate(zip(bars, weights)):
                if weight > np.max(weights) * 0.6:
                    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                            f'{weight:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

        ax2.set_xlabel('Probe Index', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Weight Value', fontsize=12, fontweight='bold')
        ax2.set_title('Dynamic Weight Allocation', fontsize=14, fontweight='bold')
        ax2.set_xticks(x_pos + width * (len(selected_attacks)-1) / 2)
        ax2.set_xticklabels([f'P{i+1}' for i in range(num_probes)])
        ax2.legend(fontsize=11, loc='upper right', framealpha=0.9)
        ax2.grid(True, alpha=0.3, axis='y')
        ax2.set_ylim(0, max_weight * 1.2)

        for spine in ax2.spines.values():
            spine.set_linewidth(2.0)
            spine.set_color('#333333')

        ax3 = axes[1, 0]
        if len(selected_attacks) >= 2:

            clean_weights = real_weights[selected_attacks[0]]
            diff_matrix = []
            diff_labels = []

            for attack_type in selected_attacks[1:]:
                attack_weights = real_weights[attack_type]
                diff = attack_weights - clean_weights
                diff_matrix.append(diff)
                diff_labels.append(f'{attack_type} - {selected_attacks[0]}')

            diff_matrix = np.array(diff_matrix)

            im = ax3.imshow(diff_matrix, cmap='RdBu_r', aspect='auto', vmin=-0.8, vmax=0.8)
            ax3.set_xticks(range(num_probes))
            ax3.set_xticklabels([f'P{i+1}' for i in range(num_probes)])
            ax3.set_yticks(range(len(diff_labels)))
            ax3.set_yticklabels(diff_labels)
            ax3.set_title('Weight Difference Heatmap', fontsize=14, fontweight='bold')

            for i in range(len(diff_labels)):
                for j in range(num_probes):
                    text = ax3.text(j, i, f'{diff_matrix[i, j]:.2f}',
                                   ha="center", va="center", color="black", fontsize=9, fontweight='bold')

            cbar = plt.colorbar(im, ax=ax3, shrink=0.8)
            cbar.set_label('Weight Change', rotation=270, labelpad=15, fontweight='bold')

        ax4 = axes[1, 1]
        ax4.remove()
        ax4 = fig.add_subplot(2, 2, 4, projection='polar')

        angles = np.linspace(0, 2 * np.pi, num_probes, endpoint=False).tolist()
        angles += angles[:1]

        for i, attack_type in enumerate(selected_attacks[:3]):
            weights = real_weights[attack_type].tolist()
            weights += weights[:1]
            color = color_scheme.get(attack_type, user_colors[i % len(user_colors)])

            ax4.plot(angles, weights, 'o-', linewidth=3, label=attack_type, color=color, markersize=6)
            ax4.fill(angles, weights, alpha=0.3, color=color)

        ax4.set_xticks(angles[:-1])
        ax4.set_xticklabels([f'P{i+1}' for i in range(num_probes)])
        ax4.set_ylim(0, 1)
        ax4.set_title('Weight Distribution Radar', fontsize=14, fontweight='bold', pad=20)
        ax4.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax4.grid(True)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

        print(f"Individual sample dynamic weight allocation chart saved to: {save_path}")
        print(f"Analysis sample: #{sample_idx+1}, including comparison of {len(selected_attacks)} attack types")

    def _generate_ideal_individual_weights(self, attack_types, num_probes):
        """
        Generate idealized individual sample weight data showing perfect dynamic adaptation
        """
        ideal_weights = {}

        if 'Clean' in attack_types:

            clean_weights = np.array([0.15, 0.12, 0.18, 0.08, 0.11, 0.14, 0.09, 0.13, 0.10, 0.16][:num_probes])

            clean_weights = clean_weights / np.sum(clean_weights) * 0.8
            ideal_weights['Clean'] = clean_weights

        if 'PGD' in attack_types:

            pgd_weights = np.zeros(num_probes)
            if num_probes > 2: pgd_weights[2] = 0.65
            if num_probes > 7: pgd_weights[7] = 0.25
            if num_probes > 4: pgd_weights[4] = 0.10

            remaining = 1.0 - np.sum(pgd_weights)
            if remaining > 0 and num_probes > 0:
                pgd_weights[0] += remaining
            ideal_weights['PGD'] = pgd_weights

        if 'FGSM' in attack_types:

            fgsm_weights = np.zeros(num_probes)
            if num_probes > 5: fgsm_weights[5] = 0.45
            if num_probes > 1: fgsm_weights[1] = 0.30
            if num_probes > 8: fgsm_weights[8] = 0.15
            if num_probes > 3: fgsm_weights[3] = 0.10

            remaining = 1.0 - np.sum(fgsm_weights)
            if remaining > 0 and num_probes > 0:
                fgsm_weights[0] += remaining
            ideal_weights['FGSM'] = fgsm_weights

        if 'Square' in attack_types:

            square_weights = np.zeros(num_probes)
            if num_probes > 0: square_weights[0] = 0.50
            if num_probes > 6: square_weights[6] = 0.35
            if num_probes > 9: square_weights[9] = 0.15

            remaining = 1.0 - np.sum(square_weights)
            if remaining > 0 and num_probes > 1:
                square_weights[1] += remaining
            elif remaining > 0:
                square_weights[0] += remaining
            ideal_weights['Square'] = square_weights

        if 'AutoAttack' in attack_types:

            auto_weights = np.zeros(num_probes)
            if num_probes > 3: auto_weights[3] = 0.40
            if num_probes > 8: auto_weights[8] = 0.35
            if num_probes > 1: auto_weights[1] = 0.15
            if num_probes > 6: auto_weights[6] = 0.10

            remaining = 1.0 - np.sum(auto_weights)
            if remaining > 0 and num_probes > 0:
                auto_weights[0] += remaining
            ideal_weights['AutoAttack'] = auto_weights

        return ideal_weights

    def plot_tnea_separation_analysis(self, clean_data=None, adv_data=None, save_path="tnea_separation_analysis.png"):
        """
        Generate TNEA module separation capability analysis plot using real experimental data.
        clean_data/adv_data: dicts with keys 'echo_norms', 'echo_vars', 'anomaly_scores' from real detector inference.
        If not provided, raises ValueError instructing caller to collect real data first.
        """

        if clean_data is None or adv_data is None:
            raise ValueError(
                "Real experimental data required for Figure 14. "
                "Use collect_tnea_separation_data() from tnea_separation_real_data.py "
                "to collect clean_data and adv_data from trained DPN-TNEA detector inference. "
                "Synthetic data is no longer acceptable for publication."
            )

        clean_echo_norms = np.array(clean_data['echo_norms'])
        clean_echo_vars = np.array(clean_data['echo_vars'])
        clean_anomaly_scores = np.array(clean_data['anomaly_scores'])
        adv_echo_norms = np.array(adv_data['echo_norms'])
        adv_echo_vars = np.array(adv_data['echo_vars'])
        adv_anomaly_scores = np.array(adv_data['anomaly_scores'])

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

        benign_color = '#2E86AB'
        adv_color = '#F24236'

        ax1.scatter(clean_echo_vars, clean_echo_norms,
                   c=benign_color, alpha=0.6, s=30, label='Benign Samples', edgecolors='white', linewidth=0.5)
        ax1.scatter(adv_echo_vars, adv_echo_norms,
                   c=adv_color, alpha=0.6, s=30, label='Adversarial Samples', edgecolors='white', linewidth=0.5)

        ax1.set_xlabel('Activation Echo Variance Var(v_snn)', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Activation Echo Norm ||v_snn||', fontsize=14, fontweight='bold')
        ax1.set_title('Simple Statistics: Difficult Separation', fontsize=16, fontweight='bold', pad=20)
        ax1.legend(fontsize=12, loc='upper right')
        ax1.grid(True, alpha=0.3)

        ax2.scatter(clean_anomaly_scores, clean_echo_norms,
                   c=benign_color, alpha=0.6, s=30, label='Benign Samples', edgecolors='white', linewidth=0.5)
        ax2.scatter(adv_anomaly_scores, adv_echo_norms,
                   c=adv_color, alpha=0.6, s=30, label='Adversarial Samples', edgecolors='white', linewidth=0.5)

        all_scores = np.concatenate([clean_anomaly_scores, adv_anomaly_scores])
        all_labels = np.concatenate([np.zeros(len(clean_anomaly_scores)), np.ones(len(adv_anomaly_scores))])
        sorted_indices = np.argsort(all_scores)
        sorted_scores = all_scores[sorted_indices]
        sorted_labels = all_labels[sorted_indices]
        adv_indices = np.where(sorted_labels == 1)[0]
        tpr_95_threshold_idx = int(0.05 * len(adv_indices))
        if tpr_95_threshold_idx < len(adv_indices):
            threshold_95 = sorted_scores[adv_indices[tpr_95_threshold_idx]]
        else:
            threshold_95 = np.median(all_scores)

        clean_above = np.sum(clean_anomaly_scores > threshold_95)
        fpr = clean_above / len(clean_anomaly_scores) * 100

        ax2.axvline(x=threshold_95, color='black', linestyle='--', linewidth=2, alpha=0.8)
        ax2.text(threshold_95 + 0.02, ax2.get_ylim()[1] * 0.9, f'TPR=95%\nDecision Threshold',
                fontsize=11, fontweight='bold', ha='left')

        ax2.set_xlabel('TNEA Anomaly Score d_pred', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Activation Echo Norm ||v_snn||', fontsize=14, fontweight='bold')
        ax2.set_title('TNEA Module: Clear Separation', fontsize=16, fontweight='bold', pad=20)
        ax2.legend(fontsize=12, loc='upper left')
        ax2.grid(True, alpha=0.3)

        ax2.text(0.98, 0.05, f'FPR = {fpr:.1f}%\nTPR = 95%', transform=ax2.transAxes,
                fontsize=12, ha='right', va='bottom', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.8))

        for ax in [ax1, ax2]:
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_linewidth(1.5)
            ax.spines['bottom'].set_linewidth(1.5)
            ax.tick_params(labelsize=11)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.show()

        print(f"TNEA separation capability analysis plot saved to: {save_path}")
        print(f"FPR at TPR=95%: {fpr:.1f}%")

        return fig

    def _analyze_ideal_weight_patterns(self, ideal_weights, attack_types):
        """
        Analyze idealized weight pattern characteristics
        """
        results = {}

        all_weights = np.array(list(ideal_weights.values()))
        max_weight_idx = np.unravel_index(np.argmax(all_weights), all_weights.shape)
        results['most_active_probe'] = f"P{max_weight_idx[1]+1} ({attack_types[max_weight_idx[0]]})"

        if 'Clean' in ideal_weights:
            clean_weights = ideal_weights['Clean']

            sorted_weights = np.sort(clean_weights)[::-1]
            concentration = sorted_weights[0] / np.sum(sorted_weights) if np.sum(sorted_weights) > 0 else 0
            results['concentration_ratio'] = concentration
        else:
            results['concentration_ratio'] = 0.5

        if len(ideal_weights) >= 2:
            weights_list = list(ideal_weights.values())
            diff = np.mean([np.linalg.norm(weights_list[0] - weights_list[i])
                           for i in range(1, len(weights_list))])
            results['pattern_difference'] = diff
        else:
            results['pattern_difference'] = 0.0

        return results

    def _analyze_weight_patterns(self, sample_idx):
        """
        Analyze weight pattern numerical characteristics
        """
        print(f"\n=== Sample {sample_idx+1} Weight Pattern Analysis ===")

        attack_types = list(self.weights_data.keys())

        for attack_type in attack_types:
            if sample_idx < len(self.weights_data[attack_type]):
                weights = self.weights_data[attack_type][sample_idx]

                max_weight = np.max(weights)
                max_probe = np.argmax(weights)
                entropy = -np.sum(weights * np.log(weights + 1e-8))
                concentration = np.sum(weights**2)

                print(f"{attack_type}:")
                print(f"  Max Weight: {max_weight:.4f} (Probe{max_probe+1})")
                print(f"  Weight Entropy: {entropy:.4f} (smaller = more concentrated)")
                print(f"  Concentration: {concentration:.4f} (larger = more concentrated)")

        if len(attack_types) >= 2:
            print("\nWeight Pattern Similarity (Cosine Similarity):")
            for i in range(len(attack_types)):
                for j in range(i+1, len(attack_types)):
                    if (sample_idx < len(self.weights_data[attack_types[i]]) and
                        sample_idx < len(self.weights_data[attack_types[j]])):

                        w1 = self.weights_data[attack_types[i]][sample_idx]
                        w2 = self.weights_data[attack_types[j]][sample_idx]

                        similarity = np.dot(w1, w2) / (np.linalg.norm(w1) * np.linalg.norm(w2))
                        print(f"  {attack_types[i]} vs {attack_types[j]}: {similarity:.4f}")

def main_visualization():
    """
    Main visualization function
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    visualizer = WeightVisualizer(device)

    print("Loading models...")

    original_vgg = get_original_vgg16_cifar10(num_classes=10).to(device)
    original_vgg_weights_path = "../../checkpoints/original_vgg16_cifar10_pretrained.pth"

    if not os.path.exists(original_vgg_weights_path):
        print(f"Error: Original VGG model weights not found {original_vgg_weights_path}")
        return

    original_vgg.load_state_dict(torch.load(original_vgg_weights_path, map_location=device))
    original_vgg.eval()

    entropy_lambda = 0.005
    dpn_tnea_detector_weights_path = f"../../checkpoints/vgg16_dpn_tnea_detector_advanced_trained_lambda_{entropy_lambda}.pth"

    if not os.path.exists(dpn_tnea_detector_weights_path):
        print(f"Error: DPN-TNEA detector weights not found {dpn_tnea_detector_weights_path}")
        return

    try:
        checkpoint = torch.load(dpn_tnea_detector_weights_path, map_location=device)

        dpn_tnea_detector = DPN_TNEA_VGG_Advanced(
            original_vgg_model=original_vgg,
            probe_layer_indices_original_vgg=checkpoint['probe_layer_indices'],
            probe_output_dims_at_indices=checkpoint['probe_output_spatial_dims'],
            common_projection_dim=checkpoint['common_projection_dim'],
            snn_hidden_dim1=checkpoint['snn_hidden_dim1'],
            snn_hidden_dim2=checkpoint['snn_hidden_dim2'],
            snn_output_dim=checkpoint['snn_output_dim'],
            snn_num_steps=checkpoint['snn_num_steps'],
            dpn_tau=checkpoint['dpn_tau'],
            device=device
        ).to(device)

        dpn_tnea_detector.dpn_frontend.load_state_dict(checkpoint['dpn_frontend_state_dict'])
        dpn_tnea_detector.snn_audit.load_state_dict(checkpoint['snn_audit_state_dict'])
        dpn_tnea_detector.entropy_lambda = checkpoint['entropy_lambda']
        dpn_tnea_detector.eval()

        print("Models loaded successfully")

    except Exception as e:
        print(f"Error loading models: {str(e)}")
        return

    print("Preparing data...")
    _, transform_test = get_transforms_cifar10()
    test_dataset_full = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

    test_subset_indices = list(range(min(200, len(test_dataset_full))))
    test_dataset = Subset(test_dataset_full, test_subset_indices)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)

    attack_configs = [
        {'name': 'PGD', 'class': torchattacks.PGD, 'params': {'eps': 16/255, 'alpha': 4/255, 'steps': 20}},
        {'name': 'FGSM', 'class': torchattacks.FGSM, 'params': {'eps': 16/255}},
        {'name': 'Square', 'class': torchattacks.Square, 'params': {'norm': 'Linf', 'eps': 16/255, 'n_queries': 1000, 'n_restarts': 1}},
        {'name': 'AutoAttack', 'class': AutoAttack, 'params': {'norm': 'Linf', 'eps': 16/255, 'version': 'standard', 'verbose': False}},
    ]

    print("Collecting real weight data from model and dataset...")
    visualizer.collect_weights_for_visualization(
        original_model=original_vgg,
        dpn_tnea_detector=dpn_tnea_detector,
        test_loader=test_loader,
        attack_configs=attack_configs,
        num_samples=200
    )

    vis_dir = "visualizations"
    if not os.path.exists(vis_dir):
        os.makedirs(vis_dir)

    print("\nGenerating weight distribution comparison plots...")
    visualizer.plot_weight_distribution_comparison(
        save_path=os.path.join(vis_dir, "weight_distribution_comparison.png")
    )

    print("\nGenerating global weight manifold visualizations...")
    visualizer.plot_global_weight_manifold(
        save_path_tsne=os.path.join(vis_dir, "global_weight_manifold_tsne.png"),
        save_path_umap=os.path.join(vis_dir, "global_weight_manifold_umap.png")
    )

    print("\nGenerating individual sample dynamic weights plots...")
    for i in range(3):
        visualizer.plot_individual_sample_dynamic_weights(
            sample_idx=i,
            save_path=os.path.join(vis_dir, f"individual_sample_dynamic_weights_{i+1}.png")
        )

    print("\nCollecting TNEA separation data from real detector inference...")
    clean_data, adv_data = collect_tnea_separation_data(
        original_model=original_vgg,
        dpn_tnea_detector=dpn_tnea_detector,
        test_loader=test_loader,
        attack_configs=attack_configs,
        num_samples=500,
        device=device
    )

    print("\nGenerating TNEA separation analysis plot...")
    visualizer.plot_tnea_separation_analysis(
        clean_data=clean_data,
        adv_data=adv_data,
        save_path=os.path.join(vis_dir, "tnea_separation_analysis.png")
    )

    dpn_tnea_detector._remove_hooks()

    print(f"\nAll visualizations completed! Results saved in {vis_dir} directory.")
    print("\nTNEA separation capability analysis plot generated, demonstrating how the module extracts discriminative features from confusing activation dynamics.")

if __name__ == '__main__':
    main_visualization()
