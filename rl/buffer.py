"""
Experience buffer for storing self-play data.
"""
import numpy as np
from typing import List, Tuple, Optional
from collections import deque
import random


class ExperienceBuffer:
    """
    Buffer for storing (state, MCTS policy, game outcome) tuples.
    """
    
    def __init__(self, max_size: Optional[int] = None):
        self.max_size = max_size
        self.buffer: List[Tuple[np.ndarray, np.ndarray, float]] = []
    
    def add(self, state: np.ndarray, policy: np.ndarray, outcome: float):
        """
        Add experience to buffer.
        Args:
            state: Board state (9, 9) or (3, 9, 9)
            policy: MCTS policy distribution (action_size,)
            outcome: Game outcome from player's perspective (+1 win, -1 loss, 0 draw)
        """
        # Convert state to canonical 3-channel form if needed
        if state.ndim == 2:
            canonical_state = np.zeros((3, 9, 9), dtype=np.float32)
            canonical_state[0] = (state == 0).astype(np.float32)
            canonical_state[1] = (state == 1).astype(np.float32)
            canonical_state[2] = (state == 2).astype(np.float32)
        else:
            canonical_state = state.astype(np.float32)
        
        self.buffer.append((canonical_state, policy.copy(), outcome))
        
        # Remove oldest if buffer is full
        if self.max_size is not None and len(self.buffer) > self.max_size:
            self.buffer.pop(0)
    
    def add_game(self, game_history: List[Tuple[np.ndarray, np.ndarray]], outcome: float):
        """
        Add entire game history to buffer.
        Args:
            game_history: List of (state, policy) tuples
            outcome: Final game outcome from first player's perspective
        """
        for state, policy in game_history:
            self.add(state, policy, outcome)
            outcome = -outcome  # Flip for opponent's perspective
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Sample a batch of experiences.
        Returns:
            states: (batch_size, 3, 9, 9)
            policies: (batch_size, action_size)
            outcomes: (batch_size,)
        """
        if len(self.buffer) < batch_size:
            batch_size = len(self.buffer)
        
        batch = random.sample(self.buffer, batch_size)
        
        states = np.array([exp[0] for exp in batch])
        policies = np.array([exp[1] for exp in batch])
        outcomes = np.array([exp[2] for exp in batch])
        
        return states, policies, outcomes
    
    def __len__(self) -> int:
        return len(self.buffer)
    
    def clear(self):
        """Clear the buffer."""
        self.buffer.clear()

