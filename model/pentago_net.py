"""
Neural network architecture for Pentago game.
AlphaZero-style dual-head network (policy + value).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional
import config


class ResidualBlock(nn.Module):
    """Residual block for the network."""
    
    def __init__(self, num_filters: int):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(num_filters)
        self.conv2 = nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(num_filters)
    
    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = F.relu(out)
        return out


class PentagoNet(nn.Module):
    """
    Neural network for Pentago game.
    Input: 3-channel board state (empty, player1, player2)
    Output: Policy distribution over actions, value estimate
    """
    
    def __init__(self, board_size: int = 9, action_size: int = 1458,
                 num_res_blocks: int = 6, num_filters: int = 128,
                 value_head_size: int = 256):
        super(PentagoNet, self).__init__()
        self.board_size = board_size
        self.action_size = action_size
        
        # Initial convolutional layer
        self.conv_input = nn.Conv2d(3, num_filters, kernel_size=3, padding=1)
        self.bn_input = nn.BatchNorm2d(num_filters)
        
        # Residual blocks
        self.res_blocks = nn.ModuleList([
            ResidualBlock(num_filters) for _ in range(num_res_blocks)
        ])
        
        # Policy head
        self.policy_conv = nn.Conv2d(num_filters, 32, kernel_size=1)
        self.policy_bn = nn.BatchNorm2d(32)
        self.policy_fc = nn.Linear(32 * board_size * board_size, action_size)
        
        # Value head
        self.value_conv = nn.Conv2d(num_filters, 32, kernel_size=1)
        self.value_bn = nn.BatchNorm2d(32)
        self.value_fc1 = nn.Linear(32 * board_size * board_size, value_head_size)
        self.value_fc2 = nn.Linear(value_head_size, 1)
    
    def forward(self, x):
        """
        Forward pass.
        Args:
            x: Batch of board states, shape (batch_size, 3, 9, 9)
        Returns:
            policy: Policy distribution, shape (batch_size, action_size)
            value: Value estimate, shape (batch_size, 1)
        """
        # Input convolution
        x = F.relu(self.bn_input(self.conv_input(x)))
        
        # Residual blocks
        for res_block in self.res_blocks:
            x = res_block(x)
        
        # Policy head
        policy = F.relu(self.policy_bn(self.policy_conv(x)))
        policy = policy.view(policy.size(0), -1)
        policy = self.policy_fc(policy)
        policy = F.log_softmax(policy, dim=1)
        
        # Value head
        value = F.relu(self.value_bn(self.value_conv(x)))
        value = value.view(value.size(0), -1)
        value = F.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value))
        
        return policy, value
    
    def predict(self, board_state: np.ndarray, device: Optional[torch.device] = None):
        """
        Predict policy and value for a single board state.
        Args:
            board_state: Canonical board state (3, 9, 9) or (9, 9)
            device: Torch device
        Returns:
            policy: Policy distribution (action_size,)
            value: Value estimate (scalar)
        """
        if device is None:
            device = next(self.parameters()).device
        
        self.eval()
        with torch.no_grad():
            # Convert to tensor and add batch dimension
            if board_state.ndim == 2:
                # Convert (9, 9) to (3, 9, 9) - one-hot encoding
                board_tensor = np.zeros((3, 9, 9), dtype=np.float32)
                board_tensor[0] = (board_state == 0).astype(np.float32)  # Empty
                board_tensor[1] = (board_state == 1).astype(np.float32)  # Player 1
                board_tensor[2] = (board_state == 2).astype(np.float32)  # Player 2
            else:
                board_tensor = board_state
            
            board_tensor = torch.FloatTensor(board_tensor).unsqueeze(0).to(device)
            policy, value = self.forward(board_tensor)
            
            policy = torch.exp(policy).squeeze(0).cpu().numpy()
            value = value.squeeze(0).cpu().item()
        
        return policy, value

