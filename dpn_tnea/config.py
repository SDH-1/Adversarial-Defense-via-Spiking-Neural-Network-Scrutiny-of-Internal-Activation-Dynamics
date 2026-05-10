PROBE_CONFIGS = {
    "vgg16": {
        "layer_names": ["features.6", "features.13", "features.23", "features.33", "features.43"],
        "num_probes": 5
    },
    "resnet50": {
        "layer_names": ["layer1", "layer2", "layer3", "layer4"],
        "num_probes": 4
    },
    "wrn3410": {
        "layer_names": ["block1", "block2", "block3"],
        "num_probes": 3
    },
    "vit_b16": {
        "layer_names": ["encoder.layers.3", "encoder.layers.7", "encoder.layers.11"],
        "num_probes": 3
    }
}

TRAIN = dict(
    batch_size=32,
    clean_ratio=0.5,
    epochs=50,
    lr=0.001,
    optimizer="AdamW",
    weight_decay=0.01,
    train_samples=30000,
    eval_samples=1000
)

ATTACK_POOL = dict(pgd=0.333, dtmi=0.333, cw=0.334)

TRAIN_ATTACK = dict(eps=8 / 255, alpha=2 / 255, steps=7)

SENSITIVITY = dict(use_true_label_prob=0.5)

TNEA = dict(
    num_steps=15,
    proj_dim=256,
    hidden1=1024,
    hidden2=512,
    output_dim=2,
    lif_threshold=1.0,
    lif_decay=0.25,
    surrogate_beta=25.0,
    dpn_tau=0.5
)

LOSS = dict(
    contrastive_weight=0.1,
    contrastive_margin=0.3,
    entropy_lambda=0.005
)

ADAPTIVE = dict(
    steps=100,
    restarts=20,
    alpha=8 / 255 / 4,
    gamma_values=[0.1, 0.5, 1.0, 2.0, 5.0],
    eot_samples=30,
    convergence_restarts=50,
    worst_case_gamma=1.0,
    lambda_det=5.0,
    margin=0.1
)

CALIBRATION = dict(target_fpr=0.01, percentile=99)

SEEDS = [42, 123, 999]

CIFAR10_TRAIN_TRANSFORM = dict(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616])
CIFAR10_EVAL_TRANSFORM = dict(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616])
IMAGENET_TRANSFORM = dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

POOL_SIZE = len(PROBE_CONFIGS)

