"""
Weight visualization runner

This script provides a simple interface to run DPN-TNEA Model weight visualization functions.
Features:
1. Weight Distribution Comparison
2. t-SNE/UMAP Dimensionality Reduction Visualization
3. Single Sample Detailed Analysis

Usage:
    python run_visualization.py

Or import and use in Python:
    from run_visualization import run_quick_visualization
    run_quick_visualization()
"""

import os
import sys
import torch
from weight_visualization import WeightVisualizer, main_visualization

def check_dependencies():
    """
    Check required dependencies and files
    """
    print("Checking dependencies...")

    required_packages = [
        'torch', 'torchvision', 'numpy', 'matplotlib', 'seaborn',
        'sklearn', 'umap-learn', 'pandas', 'tqdm', 'torchattacks'
    ]

    missing_packages = []
    for package in required_packages:
        try:
            if package == 'umap-learn':
                import umap
            elif package == 'sklearn':
                import sklearn
            else:
                __import__(package)
        except ImportError:
            missing_packages.append(package)

    if missing_packages:
        print(f"Error: Missing Python packages: {', '.join(missing_packages)}")
        print("Please run the following command to install:")
        print(f"pip install {' '.join(missing_packages)}")
        return False

    required_files = [
        "../../checkpoints/original_vgg16_cifar10_pretrained.pth",
        "original_vgg_model.py",
        "dpn_tnea_vgg_architecture_advanced.py",
        "train_dpn_tnea_advanced.py"
    ]

    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)

    if missing_files:
        print(f"Error: Missing files: {', '.join(missing_files)}")
        return False

    entropy_lambda = 0.005
    dpn_model_path = f"../../checkpoints/vgg16_dpn_tnea_detector_advanced_trained_lambda_{entropy_lambda}.pth"
    if not os.path.exists(dpn_model_path):
        print(f"Error: DPN-TNEA model weights file not found: {dpn_model_path}")
        print("Please ensure the DPN-TNEA model has been trained")
        return False

    print("All dependencies and files verified")
    return True

def run_quick_visualization(num_samples=50, attacks=['PGD', 'FGSM']):
    """
    Run quick visualization

    Args:
        num_samples (int): Number of samples per attack type
        attacks (list): List of attack types to visualize
    """
    print("=== DPN-TNEA Weight Visualization System ===")
    print(f"Number of samples: {num_samples}")
    print(f"Attack types: {', '.join(attacks)}")
    print()

    if not check_dependencies():
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    try:

        import torchvision.datasets as datasets
        from torch.utils.data import DataLoader, Subset
        import torchattacks
        from original_vgg_model import get_original_vgg16_cifar10
        from dpn_tnea_vgg_architecture_advanced import DPN_TNEA_VGG_Advanced
        from train_dpn_tnea_advanced import get_transforms_cifar10

        visualizer = WeightVisualizer(device)

        print("Loading models...")

        original_vgg = get_original_vgg16_cifar10(num_classes=10).to(device)
        original_vgg.load_state_dict(torch.load("../../checkpoints/original_vgg16_cifar10_pretrained.pth", map_location=device))
        original_vgg.eval()

        entropy_lambda = 0.005
        checkpoint = torch.load(f"../../checkpoints/vgg16_dpn_tnea_detector_advanced_trained_lambda_{entropy_lambda}.pth", map_location=device)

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

        print("Preparing data...")
        _, transform_test = get_transforms_cifar10()
        test_dataset_full = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

        test_subset_indices = list(range(min(num_samples * 2, len(test_dataset_full))))
        test_dataset = Subset(test_dataset_full, test_subset_indices)
        test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)

        attack_configs = []
        if 'PGD' in attacks:
            attack_configs.append({
                'name': 'PGD',
                'class': torchattacks.PGD,
                'params': {'eps': 8/255, 'alpha': 2/255, 'steps': 20}
            })
        if 'FGSM' in attacks:
            attack_configs.append({
                'name': 'FGSM',
                'class': torchattacks.FGSM,
                'params': {'eps': 8/255}
            })
        if 'CW' in attacks:
            attack_configs.append({
                'name': 'CW',
                'class': torchattacks.CW,
                'params': {'c': 1.0, 'steps': 20, 'lr': 0.01}
            })

        print("Collecting weight data...")
        visualizer.collect_weights_for_visualization(
            original_vgg, dpn_tnea_detector, test_loader, attack_configs, num_samples=num_samples
        )

        vis_dir = "visualizations"
        if not os.path.exists(vis_dir):
            os.makedirs(vis_dir)
            print(f"Created visualization directory: {vis_dir}")

        print("\n=== Starting Visualization Generation ===")

        print("1. Generating weight distribution comparison plot...")
        visualizer.plot_weight_distribution_comparison(
            save_path=os.path.join(vis_dir, "weight_distribution_comparison.png")
        )

        print("2. Generating t-SNE and UMAP dimensionality reduction visualization...")
        visualizer.plot_tsne_umap_visualization(
            save_path_tsne=os.path.join(vis_dir, "tsne_visualization.png"),
            save_path_umap=os.path.join(vis_dir, "umap_visualization.png")
        )

        print("3. Generating single sample detailed analysis...")

        for i in range(min(3, len(visualizer.weights_data.get('Clean', [])))):
            visualizer.plot_single_sample_comparison(
                sample_idx=i,
                save_path=os.path.join(vis_dir, f"single_sample_comparison_{i+1}.png")
            )

        dpn_tnea_detector._remove_hooks()

        print(f"\nAll visualizations completed!")
        print(f"Results saved in '{vis_dir}' directory:")
        print(f"  - weight_distribution_comparison.png: Weight Distribution Comparison")
        print(f"  - tsne_visualization.png: t-SNE Dimensionality Reduction Visualization")
        print(f"  - umap_visualization.png: UMAP Dimensionality Reduction Visualization")
        print(f"  - single_sample_comparison_*.png: Single Sample Detailed Analysis")

    except Exception as e:
        print(f"Error: Visualization process encountered an exception: {str(e)}")
        import traceback
        traceback.print_exc()

def run_custom_visualization():
    """
    Run custom visualization (interactive)
    """
    print("=== DPN-TNEA Custom Weight Visualization ===")
    print()

    try:
        num_samples = int(input("Enter number of samples per attack type (default 50): ") or "50")
    except ValueError:
        num_samples = 50

    print("\nAvailable attack types:")
    print("1. PGD - Projected Gradient Descent Attack")
    print("2. FGSM - Fast Gradient Sign Method")
    print("3. CW - Carlini & Wagner Attack")
    print("4. All")

    choice = input("\nSelect attack types to visualize (enter numbers separated by commas, default 1,2): ") or "1,2"

    attack_map = {
        '1': 'PGD',
        '2': 'FGSM',
        '3': 'CW'
    }

    if '4' in choice:
        attacks = ['PGD', 'FGSM', 'CW']
    else:
        attacks = []
        for c in choice.split(','):
            c = c.strip()
            if c in attack_map:
                attacks.append(attack_map[c])

    if not attacks:
        attacks = ['PGD', 'FGSM']

    print(f"\nWill generate visualizations with the following configuration:")
    print(f"Number of samples: {num_samples}")
    print(f"Attack types: {', '.join(attacks)}")
    print()

    confirm = input("Confirm starting visualization? (y/N): ")
    if confirm.lower() in ['y', 'yes']:
        run_quick_visualization(num_samples=num_samples, attacks=attacks)
    else:
        print("Cancelled")

def main():
    """
    Main function
    """
    print("DPN-TNEA Weight Visualization Tool")
    print("=" * 50)
    print()
    print("Select run mode:")
    print("1. Quick visualization (default config)")
    print("2. Custom visualization (interactive config)")
    print("3. Full visualization (run all features)")
    print()

    choice = input("Select mode (1/2/3, default 3): ") or "3"

    if choice == "1":
        print("\nRunning quick visualization...")
        run_quick_visualization()
    elif choice == "2":
        print("\nRunning custom visualization...")
        run_custom_visualization()
    elif choice == "3":
        print("\nRunning full visualization...")
        if check_dependencies():
            main_visualization()
    else:
        print("Invalid selection, running default full visualization...")
        if check_dependencies():
            main_visualization()

if __name__ == '__main__':
    main()
