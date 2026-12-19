"""Ablation variants of Hybrid and TinyHybrid.

Each variant switches off one part (or changes one design choice) of the full model.
The same ten variants exist for both sizes, named "Hybrid: ..." and "Tiny: ...".
"""
from src.models.hybrid import HybridTumorClassifier, TinyHybrid

VARIANTS = {
    "No Channel Attn": dict(use_channel_attn=False),
    "No Spatial Attn": dict(use_spatial_attn=False),
    "No Transformer": dict(use_transformer=False),
    "No Attn Pooling": dict(use_attn_pooling=False),
    "No Dropout": dict(use_dropout=False),
    "No All Attn": dict(use_channel_attn=False, use_spatial_attn=False, use_attn_pooling=False),
    # 2 CNN stages instead of 3: how much does CNN depth matter?
    "Reduced CNN Layers": dict(num_cnn_layers=2),
    # The two changes that helped Hybrid on their own (no spatial attention, no dropout), combined.
    "Optimized": dict(use_spatial_attn=False, use_dropout=False),
    # Plain depthwise separable blocks, no residual (MobileNetV1 style).
    "Simple DSC": dict(block_type='simple'),
    # Inverted residual blocks (MobileNetV2 style).
    "Inverted Residual": dict(block_type='inverted'),
}

MODELS = {"Hybrid": HybridTumorClassifier, "Tiny": TinyHybrid}

HYBRID_ABLATION_NAMES = [f"Hybrid: {v}" for v in VARIANTS]
TINY_ABLATION_NAMES = [f"Tiny: {v}" for v in VARIANTS]
ABLATION_NAMES = HYBRID_ABLATION_NAMES + TINY_ABLATION_NAMES


def get_ablation_model(name, num_classes=4):
    """Build an ablation model from its name, e.g. "Tiny: No Transformer"."""
    model_key, _, variant = name.partition(": ")
    if model_key not in MODELS or variant not in VARIANTS:
        raise ValueError(f"Unknown ablation: {name}")
    return MODELS[model_key](num_classes=num_classes, **VARIANTS[variant])
