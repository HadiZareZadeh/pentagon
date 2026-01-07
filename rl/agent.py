"""
AlphaZero agent for Pentago game.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import List, Tuple, Optional, Any, Dict
from game.pentago import PentagoGame
from rl.mcts import MCTS
from rl.buffer import ExperienceBuffer
from model.pentago_net import PentagoNet
import config


class AlphaZeroAgent:
    """
    AlphaZero agent that uses MCTS for self-play and trains a neural network.
    """
    
    def __init__(self, model: Optional[PentagoNet] = None, device=None):
        self.device = device if device is not None else config.DEVICE
        self.game = PentagoGame()
        
        if model is None:
            self.model = PentagoNet(
                board_size=config.BOARD_SIZE,
                action_size=config.ACTION_SIZE,
                num_res_blocks=config.NUM_RES_BLOCKS,
                num_filters=config.NUM_FILTERS,
                value_head_size=config.VALUE_HEAD_SIZE
            ).to(self.device)
        else:
            self.model = model.to(self.device)
        
        self.mcts = MCTS(
            game=self.game,
            model=self.model,
            num_simulations=config.NUM_SIMULATIONS,
            c_puct=config.C_PUCT,
            dirichlet_alpha=config.DIRICHLET_ALPHA,
            dirichlet_epsilon=config.DIRICHLET_EPSILON,
            device=self.device
        )
        
        self.buffer = ExperienceBuffer()
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )
    
    def self_play(self, num_games: int = 100, temperature: float = 1.0,
                   temperature_threshold: int = 10, use_parallel: bool = True) -> List[Tuple[List[Tuple[np.ndarray, np.ndarray]], float]]:
        """
        Play games against itself and collect training data.
        Args:
            num_games: Number of games to play
            temperature: Temperature for action sampling
            temperature_threshold: After this many moves, use temperature=0
            use_parallel: Whether to use parallel processing (if False, uses sequential)
        Returns:
            List of game histories, each containing (state, policy) tuples
        """
        # Use parallel self-play if enabled and multiple workers available
        if use_parallel and config.NUM_WORKERS > 1:
            try:
                from rl.parallel_self_play import parallel_self_play
                return parallel_self_play(
                    model=self.model,
                    num_games=num_games,
                    num_workers=config.NUM_WORKERS,
                    temperature=temperature,
                    temperature_threshold=temperature_threshold,
                    num_simulations=config.NUM_SIMULATIONS,
                    c_puct=config.C_PUCT,
                    dirichlet_alpha=config.DIRICHLET_ALPHA,
                    dirichlet_epsilon=config.DIRICHLET_EPSILON
                )
            except Exception as e:
                print(f"Warning: Parallel self-play failed ({e}), falling back to sequential")
                # Fall through to sequential implementation
        
        # Sequential self-play (fallback or if parallel disabled)
        all_game_histories = []
        
        # Try to import tqdm for progress bar (optional)
        try:
            from tqdm import tqdm
            game_iterator = tqdm(range(num_games), desc="Self-play games", leave=False)
        except ImportError:
            game_iterator = range(num_games)
        
        for game_idx in game_iterator:
            self.game.reset()
            game_history = []
            move_count = 0
            
            while not self.game.is_terminal():
                state = self.game.get_state()
                valid_actions = self.game.get_valid_actions()
                
                if len(valid_actions) == 0:
                    break
                
                # Use temperature based on move count
                current_temp = temperature if move_count < temperature_threshold else 0.0
                
                # Get action from MCTS
                action = self.mcts.get_action(
                    state,
                    valid_actions,
                    temperature=current_temp,
                    add_noise=(move_count < temperature_threshold)
                )
                
                # Get MCTS policy for training
                policy = self.mcts.search(state, valid_actions, add_noise=False)
                
                # Store state and policy
                game_history.append((state.copy(), policy.copy()))
                
                # Execute action
                _, reward, done, _ = self.game.step(action)
                move_count += 1
            
            # Determine outcome
            if self.game.winner == 1:
                outcome = 1.0  # First player wins
            elif self.game.winner == 2:
                outcome = -1.0  # Second player wins
            else:
                outcome = 0.0  # Draw
            
            all_game_histories.append((game_history, outcome))
        
        return all_game_histories
    
    def train(self, epochs: int = 10, batch_size: int = 32) -> dict:
        """
        Train the neural network on collected experiences.
        Args:
            epochs: Number of training epochs
            batch_size: Batch size for training
        Returns:
            Dictionary with training statistics (policy_loss, value_loss, total_loss)
        """
        if len(self.buffer) < batch_size:
            return {
                'policy_loss': 0.0,
                'value_loss': 0.0,
                'total_loss': 0.0
            }
        
        self.model.train()
        
        # Initialize losses in case epochs is 0
        policy_loss = torch.tensor(0.0)
        value_loss = torch.tensor(0.0)
        total_loss = torch.tensor(0.0)
        
        for epoch in range(epochs):
            states, policies, outcomes = self.buffer.sample(batch_size)
            
            # Convert to tensors
            states_tensor = torch.FloatTensor(states).to(self.device)
            policies_tensor = torch.FloatTensor(policies).to(self.device)
            outcomes_tensor = torch.FloatTensor(outcomes).unsqueeze(1).to(self.device)
            
            # Forward pass
            pred_policies, pred_values = self.model(states_tensor)
            
            # Convert log probabilities to probabilities for loss
            pred_policies_exp = torch.exp(pred_policies)
            
            # Loss: policy cross-entropy + value MSE
            policy_loss = -torch.sum(policies_tensor * pred_policies, dim=1).mean()
            value_loss = nn.MSELoss()(pred_values, outcomes_tensor)
            total_loss = policy_loss + value_loss
            
            # Backward pass
            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()
        
        return {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'total_loss': total_loss.item()
        }
    
    def evaluate(self, opponent, num_games: int = 20) -> dict:
        """
        Evaluate agent against an opponent.
        Args:
            opponent: Another AlphaZeroAgent or random player
            num_games: Number of games to play
        Returns:
            Dictionary with win rate and statistics
        """
        wins = 0
        losses = 0
        draws = 0
        
        for _ in range(num_games):
            self.game.reset()
            current_agent = self
            
            # Agent always plays as player 1
            while not self.game.is_terminal():
                state = self.game.get_state()
                valid_actions = self.game.get_valid_actions()
                
                if len(valid_actions) == 0:
                    break
                
                # Get action (deterministic, no noise)
                if self.game.current_player == 1:  # Agent's turn
                    action = self.mcts.get_action(
                        state, valid_actions, temperature=0.0, add_noise=False
                    )
                else:  # Opponent's turn
                    if hasattr(opponent, 'mcts'):
                        action = opponent.mcts.get_action(
                            state, valid_actions, temperature=0.0, add_noise=False
                        )
                    else:
                        # Random opponent
                        action = np.random.choice(valid_actions)
                
                self.game.step(action)
            
            # Determine result from agent's perspective (agent is player 1)
            if self.game.winner == 1:
                wins += 1
            elif self.game.winner == 2:
                losses += 1
            else:
                draws += 1
        
        return {
            'wins': wins,
            'losses': losses,
            'draws': draws,
            'win_rate': wins / num_games if num_games > 0 else 0.0
        }
    
    def save_checkpoint(self, path: str, iteration: Optional[int] = None, best_win_rate: Optional[float] = None):
        """
        Save model checkpoint.
        Args:
            path: Path to save checkpoint
            iteration: Current iteration number (optional)
            best_win_rate: Best win rate so far (optional)
        """
        checkpoint: Dict[str, Any] = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            # Include config parameters for compatibility checking
            'config': {
                'board_size': config.BOARD_SIZE,
                'action_size': config.ACTION_SIZE,
                'num_res_blocks': config.NUM_RES_BLOCKS,
                'num_filters': config.NUM_FILTERS,
                'value_head_size': config.VALUE_HEAD_SIZE,
            }
        }
        if iteration is not None:
            checkpoint['iteration'] = iteration
        if best_win_rate is not None:
            checkpoint['best_win_rate'] = best_win_rate
        torch.save(checkpoint, path)
    
    def load_checkpoint(self, path: str):
        """
        Load model checkpoint.
        Returns:
            Dictionary with optional 'iteration', 'best_win_rate', and 'config' keys
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        return {
            'iteration': checkpoint.get('iteration', None),
            'best_win_rate': checkpoint.get('best_win_rate', None),
            'config': checkpoint.get('config', None)  # Config from saved checkpoint
        }

