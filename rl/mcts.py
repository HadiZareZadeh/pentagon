"""
Monte Carlo Tree Search (MCTS) implementation for AlphaZero.
"""
import numpy as np
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
import math
from game.pentago import PentagoGame
import config


class MCTSNode:
    """Node in the MCTS tree."""
    
    def __init__(self, state: np.ndarray, parent: Optional['MCTSNode'] = None,
                 action: Optional[int] = None, prior: float = 0.0):
        self.state = state.copy()
        self.parent = parent
        self.action = action  # Action that led to this node
        self.prior = prior  # Prior probability from neural network
        
        self.visit_count = 0
        self.value_sum = 0.0
        self.children: Dict[int, 'MCTSNode'] = {}
        self.untried_actions: List[int] = []
    
    def is_fully_expanded(self) -> bool:
        """Check if all actions have been tried."""
        return len(self.untried_actions) == 0 and len(self.children) > 0
    
    def is_leaf(self) -> bool:
        """Check if node is a leaf."""
        return len(self.children) == 0
    
    def get_value(self) -> float:
        """Get average value of this node."""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count
    
    def ucb_score(self, c_puct: float) -> float:
        """Calculate UCB1 score for selection."""
        if self.visit_count == 0:
            return float('inf')
        
        exploitation = self.get_value()
        # For root node (no parent), use 1 as parent visit count
        parent_visit_count = self.parent.visit_count if self.parent is not None else 1
        exploration = c_puct * self.prior * math.sqrt(parent_visit_count) / (1 + self.visit_count)
        return exploitation + exploration
    
    def select_child(self, c_puct: float) -> 'MCTSNode':
        """Select child with highest UCB1 score."""
        return max(self.children.values(), key=lambda child: child.ucb_score(c_puct))
    
    def expand(self, action_probs: np.ndarray, valid_actions: List[int]):
        """
        Expand node by adding children for all valid actions.
        Args:
            action_probs: Policy distribution from neural network
            valid_actions: List of valid action indices
        """
        # Filter action_probs to only valid actions
        valid_probs = {}
        total_prob = 0.0
        
        for action in valid_actions:
            if action < len(action_probs):
                prob = action_probs[action]
                valid_probs[action] = prob
                total_prob += prob
        
        # Normalize
        if total_prob > 0:
            for action in valid_probs:
                valid_probs[action] /= total_prob
        
        # Create children
        for action in valid_actions:
            if action in valid_probs:
                prior = valid_probs[action]
            else:
                prior = 1.0 / len(valid_actions)  # Uniform prior if not in network output
            
            child = MCTSNode(self.state, parent=self, action=action, prior=prior)
            self.children[action] = child
            self.untried_actions = []
    
    def update(self, value: float):
        """Update node statistics after simulation."""
        self.visit_count += 1
        self.value_sum += value


class MCTS:
    """
    Monte Carlo Tree Search for AlphaZero.
    """
    
    def __init__(self, game: PentagoGame, model, num_simulations: int = 800,
                 c_puct: float = 5.0, dirichlet_alpha: float = 0.3,
                 dirichlet_epsilon: float = 0.25, device=None):
        self.game = game
        self.model = model
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon
        self.device = device
        
        if device is None:
            self.device = next(model.parameters()).device
    
    def search(self, root_state: np.ndarray, valid_actions: List[int],
               add_noise: bool = True) -> np.ndarray:
        """
        Perform MCTS search from root state.
        Args:
            root_state: Starting board state
            valid_actions: List of valid action indices
            add_noise: Whether to add Dirichlet noise to root node
        Returns:
            Policy distribution (visit counts normalized)
        """
        # Create root node
        root = MCTSNode(root_state)
        
        # Get initial policy and value from neural network
        canonical_state = self._get_canonical_state(root_state)
        action_probs, value = self.model.predict(canonical_state, self.device)
        
        # Add Dirichlet noise to root node if training
        if add_noise and len(valid_actions) > 0:
            noise = np.random.dirichlet([self.dirichlet_alpha] * len(valid_actions))
            for i, action in enumerate(valid_actions):
                if action < len(action_probs):
                    action_probs[action] = (1 - self.dirichlet_epsilon) * action_probs[action] + \
                                         self.dirichlet_epsilon * noise[i]
        
        # Normalize action_probs
        if len(valid_actions) > 0:
            valid_probs = np.zeros(len(action_probs))
            for action in valid_actions:
                if action < len(action_probs):
                    valid_probs[action] = action_probs[action]
            valid_probs = valid_probs / (valid_probs.sum() + 1e-8)
            action_probs = valid_probs
        
        # Expand root
        root.expand(action_probs, valid_actions)
        
        # Perform simulations
        for _ in range(self.num_simulations):
            # Selection: traverse to leaf
            node = root
            game_copy = self.game.copy()
            path = [root]
            
            while not node.is_leaf() and node.is_fully_expanded():
                node = node.select_child(self.c_puct)
                path.append(node)
                # Apply action to game copy
                # node.action should never be None for non-root nodes in the path
                if node.action is not None:
                    game_copy.step(node.action)
                else:
                    break  # Should not happen, but safety check
            
            # Expansion and evaluation
            if not game_copy.is_terminal():
                valid_actions_sim = game_copy.get_valid_actions()
                if len(valid_actions_sim) > 0:
                    canonical_state = self._get_canonical_state(game_copy.get_state())
                    action_probs_sim, value = self.model.predict(canonical_state, self.device)
                    node.expand(action_probs_sim, valid_actions_sim)
                else:
                    value = 0.0  # Draw
            else:
                # Terminal state - value from the player who just moved (current_player after step)
                # The game switched players after the last step, so we need value from previous player
                value = -game_copy.get_reward(game_copy.current_player)
            
            # Backup: propagate value up the tree
            # Value is from the perspective of the player who made the move to reach that node
            for node in reversed(path):
                node.update(value)
                value = -value  # Flip for parent (opponent's perspective)
        
        # Extract policy from visit counts
        visit_counts = np.zeros(self.game.get_action_size())
        for action, child in root.children.items():
            visit_counts[action] = child.visit_count
        
        # Normalize to get policy distribution
        total_visits = visit_counts.sum()
        if total_visits > 0:
            policy = visit_counts / total_visits
        else:
            # Uniform distribution if no visits
            policy = np.ones(len(valid_actions)) / len(valid_actions) if len(valid_actions) > 0 else np.ones(self.game.get_action_size()) / self.game.get_action_size()
        
        return policy
    
    def _get_canonical_state(self, state: np.ndarray) -> np.ndarray:
        """
        Convert state to canonical form (3-channel representation).
        """
        canonical = np.zeros((3, 9, 9), dtype=np.float32)
        canonical[0] = (state == 0).astype(np.float32)  # Empty
        canonical[1] = (state == 1).astype(np.float32)  # Player 1 (current player)
        canonical[2] = (state == 2).astype(np.float32)  # Player 2 (opponent)
        return canonical
    
    def get_action(self, state: np.ndarray, valid_actions: List[int],
                   temperature: float = 1.0, add_noise: bool = True) -> int:
        """
        Get action using MCTS search.
        Args:
            state: Current board state
            valid_actions: List of valid action indices
            temperature: Temperature for sampling (0 = deterministic, >0 = exploration)
            add_noise: Whether to add Dirichlet noise
        Returns:
            Selected action index
        """
        policy = self.search(state, valid_actions, add_noise=add_noise)
        
        # Sample from policy
        if temperature == 0:
            # Deterministic: choose action with highest probability
            valid_policy = np.array([policy[a] for a in valid_actions])
            action_idx = np.argmax(valid_policy)
            return valid_actions[action_idx]
        else:
            # Sample according to temperature-scaled policy
            valid_policy = np.array([policy[a] for a in valid_actions])
            valid_policy = np.power(valid_policy, 1.0 / temperature)
            valid_policy = valid_policy / valid_policy.sum()
            return np.random.choice(valid_actions, p=valid_policy)

