"""
Parallel self-play implementation using multiprocessing.
"""
import numpy as np
from typing import List, Tuple, Optional
import multiprocessing as mp
from functools import partial
from game.pentago import PentagoGame
from rl.mcts import MCTS
import torch
import config


def play_single_game(
    game_index: int,
    model_state_dict: dict,
    num_simulations: int,
    c_puct: float,
    dirichlet_alpha: float,
    dirichlet_epsilon: float,
    temperature: float,
    temperature_threshold: int,
    device_str: str
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], float]:
    """
    Play a single self-play game in a separate process.
    This function must be at module level for multiprocessing.
    Args:
        game_index: Index of the game (unused, for pool.map compatibility)
        model_state_dict: Model state dictionary
        ... (other parameters)
    """
    import os
    from model.pentago_net import PentagoNet
    
    # Set threads for this process to avoid oversubscription
    # Use fewer threads per process when using multiprocessing
    threads_per_process = max(1, (os.cpu_count() or 1) // 4)  # Use 1/4 of cores per process
    torch.set_num_threads(threads_per_process)
    os.environ['OMP_NUM_THREADS'] = str(threads_per_process)
    os.environ['MKL_NUM_THREADS'] = str(threads_per_process)
    
    # Create game (always starts fresh)
    game = PentagoGame()
    
    # Create model and load state
    model = PentagoNet(
        board_size=config.BOARD_SIZE,
        action_size=config.ACTION_SIZE,
        num_res_blocks=config.NUM_RES_BLOCKS,
        num_filters=config.NUM_FILTERS,
        value_head_size=config.VALUE_HEAD_SIZE
    )
    model.load_state_dict(model_state_dict)
    device = torch.device(device_str)
    model.to(device)
    model.eval()
    
    # Create MCTS
    mcts = MCTS(
        game=game,
        model=model,
        num_simulations=num_simulations,
        c_puct=c_puct,
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_epsilon=dirichlet_epsilon,
        device=device
    )
    
    # Play game
    game.reset()
    game_history = []
    move_count = 0
    
    while not game.is_terminal():
        state = game.get_state()
        valid_actions = game.get_valid_actions()
        
        if len(valid_actions) == 0:
            break
        
        # Use temperature based on move count
        current_temp = temperature if move_count < temperature_threshold else 0.0
        
        # Get action from MCTS
        action = mcts.get_action(
            state,
            valid_actions,
            temperature=current_temp,
            add_noise=(move_count < temperature_threshold)
        )
        
        # Get MCTS policy for training
        policy = mcts.search(state, valid_actions, add_noise=False)
        
        # Store state and policy
        game_history.append((state.copy(), policy.copy()))
        
        # Execute action
        _, reward, done, _ = game.step(action)
        move_count += 1
    
    # Determine outcome
    if game.winner == 1:
        outcome = 1.0  # First player wins
    elif game.winner == 2:
        outcome = -1.0  # Second player wins
    else:
        outcome = 0.0  # Draw
    
    return game_history, outcome


def parallel_self_play(
    model,
    num_games: int,
    num_workers: int,
    temperature: float = 1.0,
    temperature_threshold: int = 10,
    num_simulations: int = 800,
    c_puct: float = 5.0,
    dirichlet_alpha: float = 0.3,
    dirichlet_epsilon: float = 0.25
) -> List[Tuple[List[Tuple[np.ndarray, np.ndarray]], float]]:
    """
    Play multiple self-play games in parallel using multiprocessing.
    
    Args:
        model: Neural network model
        num_games: Number of games to play
        num_workers: Number of parallel workers
        temperature: Temperature for action sampling
        temperature_threshold: After this many moves, use temperature=0
        num_simulations: Number of MCTS simulations
        c_puct: Exploration constant
        dirichlet_alpha: Dirichlet noise parameter
        dirichlet_epsilon: Dirichlet noise weight
    
    Returns:
        List of game histories
    """
    # Get model state dict and device
    model_state_dict = model.state_dict()
    device_str = str(next(model.parameters()).device)
    
    # Create partial function with fixed arguments
    play_func = partial(
        play_single_game,
        model_state_dict=model_state_dict,
        num_simulations=num_simulations,
        c_puct=c_puct,
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_epsilon=dirichlet_epsilon,
        temperature=temperature,
        temperature_threshold=temperature_threshold,
        device_str=device_str
    )
    
    # Play games in parallel
    if num_workers > 1:
        with mp.Pool(processes=num_workers) as pool:
            results = pool.map(play_func, range(num_games))
    else:
        # Sequential fallback
        results = [play_func(i) for i in range(num_games)]
    
    return results

