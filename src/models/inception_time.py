# This is Rule based + Heularstic model checkout
"""
InceptionTime Deep Neural Network Architecture
Location: src/models/inception_time.py

Paper: VPN-Encrypted Network Traffic Classification Using a Time-Series Approach (IEEE TNSM 2025)

Description:
PyTorch implementation of InceptionTime specifically designed for time-series classification
of encrypted network traffic flows.
"""

import torch
import torch.nn as nn
from typing import List, Optional


class InceptionModule(nn.Module):
    def __init__(
        self,
        in_channels: int,
        nb_filters: int = 32,
        kernel_sizes: List[int] = [9, 19, 39],
        bottleneck_size: int = 32,
        use_bottleneck: bool = True
    ):
        super(InceptionModule, self).__init__()
        
        # Bottleneck layer reduces input dimension to prevent parameter explosion
        if use_bottleneck and in_channels > bottleneck_size:
            self.bottleneck = nn.Conv1d(
                in_channels=in_channels,
                out_channels=bottleneck_size,
                kernel_size=1,
                bias=False
            )
            conv_in_channels = bottleneck_size
        else:
            self.bottleneck = nn.Identity()
            conv_in_channels = in_channels
            
        # Parallel 1D temporal convolutions with varying kernel sizes
        self.conv_branches = nn.ModuleList([
            nn.Conv1d(
                in_channels=conv_in_channels,
                out_channels=nb_filters,
                kernel_size=k,
                padding=k // 2,
                bias=False
            )
            for k in kernel_sizes
        ])
        
        # Max-pooling branch for local temporal translation invariance
        self.maxpool_branch = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=nb_filters,
                kernel_size=1,
                bias=False
            )
        )
        
        total_out_channels = nb_filters * (len(kernel_sizes) + 1)
        self.batch_norm = nn.BatchNorm1d(total_out_channels)
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, in_channels, sequence_length)
        x_bottleneck = self.bottleneck(x)
        
        branch_outs = [conv(x_bottleneck) for conv in self.conv_branches]
        pool_out = self.maxpool_branch(x)
        branch_outs.append(pool_out)
        
        # Concatenate along channel dimension
        out = torch.cat(branch_outs, dim=1)
        out = self.batch_norm(out)
        return self.activation(out)


class InceptionBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        nb_filters: int = 32,
        depth: int = 3,
        kernel_sizes: List[int] = [9, 19, 39],
        bottleneck_size: int = 32
    ):
        super(InceptionBlock, self).__init__()
        self.depth = depth
        self.modules_list = nn.ModuleList()
        
        curr_in = in_channels
        for i in range(depth):
            self.modules_list.append(
                InceptionModule(
                    in_channels=curr_in,
                    nb_filters=nb_filters,
                    kernel_sizes=kernel_sizes,
                    bottleneck_size=bottleneck_size,
                    use_bottleneck=True
                )
            )
            curr_in = nb_filters * (len(kernel_sizes) + 1)
            
        out_channels = curr_in
        # Residual shortcut to match channel dimensions
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_channels)
            )
        else:
            self.shortcut = nn.BatchNorm1d(out_channels)
            
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.shortcut(x)
        out = x
        for module in self.modules_list:
            out = module(out)
        return self.relu(out + res)


class InceptionTime(nn.Module):
    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 17,
        num_blocks: int = 2,
        depth_per_block: int = 3,
        nb_filters: int = 32,
        kernel_sizes: List[int] = [9, 19, 39],
        bottleneck_size: int = 32,
        dropout: float = 0.2
    ):
        """
        Hardware and Model Validation:
        - in_channels: 4 (Signed length, IAT, Cumulative volume, Direction)
        - num_blocks=2, depth=3: 6 total Inception modules providing deep temporal abstraction
          while keeping model parameter count under 500,000 weights (~2 MB).
        - Global Average Pooling: Eliminates fully-connected layer weight explosion, making
          VRAM consumption tiny (< 250 MB on RTX 2050), allowing high batch throughput.
        """
        super(InceptionTime, self).__init__()
        
        self.blocks = nn.ModuleList()
        curr_in = in_channels
        for _ in range(num_blocks):
            block = InceptionBlock(
                in_channels=curr_in,
                nb_filters=nb_filters,
                depth=depth_per_block,
                kernel_sizes=kernel_sizes,
                bottleneck_size=bottleneck_size
            )
            self.blocks.append(block)
            curr_in = nb_filters * (len(kernel_sizes) + 1)
            
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(curr_in, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input shape: (Batch_size, Channels, Sequence_length)
        for block in self.blocks:
            x = block(x)
            
        x = self.gap(x)          # Shape: (Batch_size, Channels, 1)
        x = torch.flatten(x, 1)  # Shape: (Batch_size, Channels)
        x = self.dropout(x)
        logits = self.fc(x)      # Shape: (Batch_size, num_classes)
        return logits


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention for 1D feature maps."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Conv1d(channels, hidden, kernel_size=1)
        self.relu = nn.ReLU()
        self.fc2 = nn.Conv1d(hidden, channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        se = self.pool(x)
        se = self.relu(self.fc1(se))
        se = self.sigmoid(self.fc2(se))
        return x * se


class InceptionTimeAttention(nn.Module):
    """InceptionTime enhanced with Squeeze-and-Excitation (SE) channel attention."""

    def __init__(
        self,
        in_channels: int = 43,
        num_classes: int = 17,
        num_blocks: int = 3,
        depth_per_block: int = 3,
        nb_filters: int = 32,
        kernel_sizes: List[int] = [9, 19, 39],
        bottleneck_size: int = 32,
        dropout: float = 0.2,
        se_reduction: int = 8
    ):
        super().__init__()
        self.blocks = nn.ModuleList()
        curr_in = in_channels
        for _ in range(num_blocks):
            block = InceptionBlock(
                in_channels=curr_in,
                nb_filters=nb_filters,
                depth=depth_per_block,
                kernel_sizes=kernel_sizes,
                bottleneck_size=bottleneck_size
            )
            self.blocks.append(block)
            curr_in = nb_filters * (len(kernel_sizes) + 1)
            self.blocks.append(SEBlock(curr_in, reduction=se_reduction))

        self.gap = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(curr_in, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.fc(x)


def build_inception_model(
    in_channels: int = 43,
    num_classes: int = 17,
    num_blocks: int = 2,
    depth_per_block: int = 3,
    nb_filters: int = 32,
    kernel_sizes: Optional[List[int]] = None,
    bottleneck_size: int = 32,
    dropout: float = 0.2,
    use_attention: bool = False,
    se_reduction: int = 8
) -> nn.Module:
    """Factory that builds either standard InceptionTime or InceptionTimeAttention."""
    ks = list(kernel_sizes) if kernel_sizes is not None else [9, 19, 39]
    if use_attention:
        return InceptionTimeAttention(
            in_channels=in_channels,
            num_classes=num_classes,
            num_blocks=num_blocks,
            depth_per_block=depth_per_block,
            nb_filters=nb_filters,
            kernel_sizes=ks,
            bottleneck_size=bottleneck_size,
            dropout=dropout,
            se_reduction=se_reduction,
        )
    return InceptionTime(
        in_channels=in_channels,
        num_classes=num_classes,
        num_blocks=num_blocks,
        depth_per_block=depth_per_block,
        nb_filters=nb_filters,
        kernel_sizes=ks,
        bottleneck_size=bottleneck_size,
        dropout=dropout,
    )
