"""Hybrid CNN + Transformer classifiers.

A small CNN turns the 224x224 MRI into a grid of feature vectors (tokens), a Transformer
encoder mixes them, and a pooled vector goes to a linear head. Hybrid and TinyHybrid share
this code and differ only in their sizes (see the two classes at the end of the file).
Every part can be switched off for the ablation study (src/models/ablation.py).
"""
import torch.nn as nn
import torch.nn.functional as F
from src.models.components import ChannelAttention, SpatialAttention, TransformerEncoder, AttentionPooling


# ----------------------------------------------------------------------------------------
# CNN blocks. The block type is an ablation: residual (default), simple, inverted.
# ----------------------------------------------------------------------------------------

class DepthwiseSeparableConv(nn.Module):
    """Depthwise 3x3 conv, pointwise 1x1 conv, BatchNorm, ReLU (MobileNetV1 style).

    Used inside EfficientResidualBlock, and on its own as the 'simple' block type
    (no residual connection, about half the compute of the residual block).
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=kernel_size,
            stride=stride, padding=padding, groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.relu(x)


class EfficientResidualBlock(nn.Module):
    """Two depthwise separable convolutions with a residual connection (the default block)."""
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = DepthwiseSeparableConv(in_channels, out_channels, stride=stride)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, groups=out_channels, bias=False),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out += self.shortcut(x)
        return self.relu(out)


class InvertedResidualBlock(nn.Module):
    """Expand (1x1), depthwise (3x3), project (1x1, linear) with a residual (MobileNetV2 style)."""
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=2):
        super().__init__()
        self.use_residual = (stride == 1 and in_channels == out_channels)
        hidden_dim = in_channels * expand_ratio

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
            ])
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride,
                      padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # Projection is linear: no activation after it.
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        self.conv = nn.Sequential(*layers)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        if self.use_residual:
            return x + self.conv(x)
        return self.conv(x) + self.shortcut(x)


BLOCKS = {
    'residual': EfficientResidualBlock,
    'simple': DepthwiseSeparableConv,
    'inverted': InvertedResidualBlock,
}


def get_block(block_type):
    if block_type not in BLOCKS:
        raise ValueError(f"Unknown block_type: {block_type}. Choose from {list(BLOCKS)}")
    return BLOCKS[block_type]


# ----------------------------------------------------------------------------------------
# Tokenizer and model
# ----------------------------------------------------------------------------------------

class CNNTokenizer(nn.Module):
    """CNN that turns a (B, 1, 224, 224) image into (B, N, hidden_dim) tokens.

    initial conv (8 ch, 224x224)
      -> layer1 (8 ch)  -> max pool 2 (112x112)
      -> layer2 (16 ch) -> max pool 2 (56x56)
      -> layer3 (stage3_channels) -> max pool final_pool
      -> channel attention -> spatial attention -> 1x1 conv to hidden_dim -> flatten

    With num_cnn_layers=2, layer3 is skipped but the last pooling still runs, so the
    token grid has the same size: 28x28 (784 tokens) for final_pool=2, 14x14 (196) for 4.
    """
    def __init__(self, in_channels=1, hidden_dim=256, use_channel_attn=True, use_spatial_attn=True,
                 num_cnn_layers=3, block_type='residual', stage3_channels=32, final_pool=2):
        super().__init__()
        self.num_cnn_layers = num_cnn_layers
        self.final_pool = final_pool
        Block = get_block(block_type)

        self.initial = nn.Sequential(
            nn.Conv2d(in_channels, 8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True)
        )
        self.layer1 = Block(8, 8)
        self.layer2 = Block(8, 16)
        if num_cnn_layers >= 3:
            self.layer3 = Block(16, stage3_channels)
            final_channels = stage3_channels
        else:
            self.layer3 = None
            final_channels = 16

        self.use_channel_attn = use_channel_attn
        self.use_spatial_attn = use_spatial_attn
        if use_channel_attn:
            self.channel_attention = ChannelAttention(final_channels)
        if use_spatial_attn:
            self.spatial_attention = SpatialAttention(final_channels)

        self.project = nn.Conv2d(final_channels, hidden_dim, kernel_size=1)

    def forward(self, x):
        x = self.initial(x)
        x = F.max_pool2d(self.layer1(x), 2)
        x = F.max_pool2d(self.layer2(x), 2)
        if self.layer3 is not None:
            x = self.layer3(x)
        x = F.max_pool2d(x, self.final_pool)

        if self.use_channel_attn:
            x = self.channel_attention(x)
        if self.use_spatial_attn:
            x = self.spatial_attention(x)

        x = self.project(x)
        return x.flatten(2).transpose(1, 2)  # (B, H*W, hidden_dim)


class HybridClassifier(nn.Module):
    """CNN tokenizer -> Transformer encoder -> attention pooling -> dropout -> LayerNorm + Linear.

    The use_* flags, num_cnn_layers and block_type are the ablation switches. Without the
    Transformer the tokens go straight to pooling; without attention pooling they are averaged.
    """
    def __init__(self, in_channels, num_classes, hidden_dim,
                 stage3_channels, final_pool, depth, heads, mlp_dim, max_seq_len,
                 use_channel_attn=True, use_spatial_attn=True,
                 use_transformer=True, use_attn_pooling=True, use_dropout=True,
                 num_cnn_layers=3, block_type='residual'):
        super().__init__()
        self.tokenizer = CNNTokenizer(
            in_channels=in_channels,
            hidden_dim=hidden_dim,
            use_channel_attn=use_channel_attn,
            use_spatial_attn=use_spatial_attn,
            num_cnn_layers=num_cnn_layers,
            block_type=block_type,
            stage3_channels=stage3_channels,
            final_pool=final_pool,
        )

        self.use_transformer = use_transformer
        if use_transformer:
            self.transformer = TransformerEncoder(
                dim=hidden_dim, depth=depth, heads=heads, mlp_dim=mlp_dim, max_seq_len=max_seq_len
            )

        self.use_attn_pooling = use_attn_pooling
        if use_attn_pooling:
            self.attn_pool = AttentionPooling(hidden_dim)

        self.use_dropout = use_dropout
        if use_dropout:
            self.dropout = nn.Dropout(0.2)

        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        x = self.tokenizer(x)
        if self.use_transformer:
            x = self.transformer(x)
        x = self.attn_pool(x) if self.use_attn_pooling else x.mean(dim=1)
        if self.use_dropout:
            x = self.dropout(x)
        return self.head(x)


class HybridTumorClassifier(HybridClassifier):
    """Hybrid: CNN 8->16->32 channels, 28x28 = 784 tokens of 256 dims,
    Transformer with 4 layers, 4 heads, MLP 512. About 2.25M parameters, 2.95 GMACs.

    784 tokens + CLS exceed max_seq_len=512, so the positional embedding is interpolated
    to 785 positions (see TransformerEncoder).
    """
    def __init__(self, in_channels=1, hidden_dim=256, num_classes=4, **ablation):
        super().__init__(in_channels, num_classes, hidden_dim,
                         stage3_channels=32, final_pool=2,
                         depth=4, heads=4, mlp_dim=512, max_seq_len=512, **ablation)


class TinyHybrid(HybridClassifier):
    """TinyHybrid: CNN 8->16->24 channels, 14x14 = 196 tokens of 64 dims,
    Transformer with 2 layers, 2 heads, MLP 128. About 0.089M parameters, 0.055 GMACs.
    """
    def __init__(self, in_channels=1, num_classes=4, hidden_dim=64, **ablation):
        super().__init__(in_channels, num_classes, hidden_dim,
                         stage3_channels=24, final_pool=4,
                         depth=2, heads=2, mlp_dim=128, max_seq_len=256, **ablation)
