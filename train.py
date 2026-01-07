"""
Training script for Pentago AlphaZero agent.
"""
import os
import argparse
from typing import Optional
import torch
import numpy as np
from tqdm import tqdm
from rl.agent import AlphaZeroAgent
from model.pentago_net import PentagoNet
from utils.stats_logger import StatsLogger
import config


def find_latest_checkpoint(checkpoint_dir: str) -> Optional[str]:
    """
    Find the latest checkpoint file in the checkpoint directory.
    Returns the path to the latest checkpoint, or None if none found.
    """
    if not os.path.exists(checkpoint_dir):
        return None
    
    checkpoint_files = []
    for filename in os.listdir(checkpoint_dir):
        if filename.endswith('.pth'):
            filepath = os.path.join(checkpoint_dir, filename)
            # Get modification time
            mtime = os.path.getmtime(filepath)
            checkpoint_files.append((mtime, filepath, filename))
    
    if not checkpoint_files:
        return None
    
    # Sort by modification time (newest first)
    checkpoint_files.sort(reverse=True)
    return checkpoint_files[0][1]


def main():
    """Main training loop."""
    parser = argparse.ArgumentParser(description='Train Pentago AlphaZero agent')
    parser.add_argument('--resume', type=str, default=True, nargs='?', const=True,
                       help='Resume from checkpoint. If no path provided, uses latest checkpoint.')
    parser.add_argument('--resume-iteration', type=int, default=None,
                       help='Iteration number to resume from (auto-detected from checkpoint if not specified)')
    args = parser.parse_args()
    
    # Create directories
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)
    
    # Initialize stats logger
    stats_logger = StatsLogger()
    
    # Initialize agent
    print("Initializing AlphaZero agent...")
    agent = AlphaZeroAgent(device=config.DEVICE)
    print(f"Using device: {config.DEVICE}")
    print(f"Model parameters: {sum(p.numel() for p in agent.model.parameters()):,}")
    print(f"CPU cores available: {os.cpu_count()}")
    print(f"Using {config.NUM_WORKERS} workers for parallel self-play")
    print(f"Batch size: {config.BATCH_SIZE}")
    print(f"Games per iteration: {config.NUM_GAMES_PER_ITERATION}")
    print(f"Stats will be saved to: {stats_logger.log_file}\n")
    
    best_win_rate = 0.0
    start_iteration = 0
    
    # Resume from checkpoint if provided
    if args.resume:
        # Determine checkpoint path
        if args.resume is True or args.resume == '':
            # No path provided, find latest checkpoint
            checkpoint_path = find_latest_checkpoint(config.CHECKPOINT_DIR)
            if checkpoint_path is None:
                print("Warning: No checkpoints found. Starting training from scratch.")
                checkpoint_path = None
            else:
                print(f"Found latest checkpoint: {checkpoint_path}")
        else:
            # Path provided
            checkpoint_path = args.resume
        
        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"\nResuming from checkpoint: {checkpoint_path}")
            checkpoint_info = agent.load_checkpoint(checkpoint_path)
            
            # Get iteration number
            if args.resume_iteration is not None:
                start_iteration = args.resume_iteration
            elif checkpoint_info.get('iteration') is not None:
                start_iteration = checkpoint_info['iteration']
            else:
                # Try to extract from filename (e.g., "checkpoint_iter_100.pth" -> 100)
                filename = os.path.basename(checkpoint_path)
                if 'iter_' in filename:
                    try:
                        start_iteration = int(filename.split('iter_')[1].split('.')[0])
                    except:
                        print("Warning: Could not extract iteration number. Starting from iteration 0.")
                        start_iteration = 0
                else:
                    print("Warning: Could not determine iteration number. Starting from iteration 0.")
                    start_iteration = 0
            
            # Get best win rate
            if checkpoint_info.get('best_win_rate') is not None:
                best_win_rate = checkpoint_info['best_win_rate']
            
            print(f"Resuming from iteration {start_iteration}")
            if best_win_rate > 0:
                print(f"Previous best win rate: {best_win_rate:.2%}")
        elif checkpoint_path:
            print(f"Warning: Checkpoint file not found: {checkpoint_path}")
            print("Starting training from scratch.")
    
    iteration = start_iteration
    
    # Progress bar for iterations
    iteration_pbar = tqdm(
        range(start_iteration + 1, config.NUM_ITERATIONS + 1),
        desc="Training",
        unit="iter",
        initial=start_iteration,
        total=config.NUM_ITERATIONS
    )
    
    try:
        for iteration in iteration_pbar:
            iteration_pbar.set_description(f"Iteration {iteration}/{config.NUM_ITERATIONS}")
            
            # Self-play
            iteration_pbar.set_postfix({"phase": "Self-play"})
            game_histories = agent.self_play(
                num_games=config.NUM_GAMES_PER_ITERATION,
                temperature=config.TEMPERATURE,
                temperature_threshold=config.TEMPERATURE_THRESHOLD
            )
            
            # Calculate self-play stats
            self_play_wins = sum(1 for _, outcome in game_histories if outcome > 0)
            self_play_losses = sum(1 for _, outcome in game_histories if outcome < 0)
            self_play_draws = sum(1 for _, outcome in game_histories if outcome == 0)
            avg_game_length = np.mean([len(gh) for gh, _ in game_histories])
            
            # Add games to buffer
            iteration_pbar.set_postfix({"phase": "Buffer update"})
            for game_history, outcome in game_histories:
                agent.buffer.add_game(game_history, outcome)
            
            buffer_size = len(agent.buffer)
            
            # Train network
            train_stats = None
            if buffer_size >= config.BATCH_SIZE:
                iteration_pbar.set_postfix({"phase": "Training"})
                train_stats = agent.train(
                    epochs=config.EPOCHS_PER_UPDATE,
                    batch_size=config.BATCH_SIZE
                )
            
            # Evaluation
            eval_stats = None
            if iteration % config.EVAL_FREQUENCY == 0:
                iteration_pbar.set_postfix({"phase": "Evaluation"})
                
                wins = 0
                eval_game_lengths = []
                for _ in tqdm(range(config.EVAL_GAMES), desc="  Eval games", leave=False):
                    agent.game.reset()
                    move_count = 0
                    while not agent.game.is_terminal():
                        state = agent.game.get_state()
                        valid_actions = agent.game.get_valid_actions()
                        if len(valid_actions) == 0:
                            break
                        
                        # Agent's move (player 1)
                        if agent.game.current_player == 1:
                            action = agent.mcts.get_action(
                                state, valid_actions, temperature=0.0, add_noise=False
                            )
                        else:  # Random opponent (player 2)
                            action = np.random.choice(valid_actions)
                        
                        agent.game.step(action)
                        move_count += 1
                    
                    # Agent is player 1
                    if agent.game.winner == 1:
                        wins += 1
                    eval_game_lengths.append(move_count)
                
                win_rate = wins / config.EVAL_GAMES
                eval_stats = {
                    'eval_wins': wins,
                    'eval_losses': config.EVAL_GAMES - wins,
                    'eval_win_rate': win_rate,
                    'eval_avg_game_length': np.mean(eval_game_lengths)
                }
                
                # Save best model
                if win_rate > best_win_rate:
                    best_win_rate = win_rate
                    agent.save_checkpoint(config.BEST_MODEL_PATH, iteration=iteration, best_win_rate=best_win_rate)
            
            # Log statistics
            iteration_stats = {
                'buffer_size': buffer_size,
                'self_play_wins': self_play_wins,
                'self_play_losses': self_play_losses,
                'self_play_draws': self_play_draws,
                'avg_game_length': float(avg_game_length),
                'best_win_rate': best_win_rate
            }
            
            if train_stats:
                iteration_stats.update({
                    'policy_loss': float(train_stats['policy_loss']),
                    'value_loss': float(train_stats['value_loss']),
                    'total_loss': float(train_stats['total_loss'])
                })
            
            if eval_stats:
                iteration_stats.update(eval_stats)
            
            stats_logger.log_iteration(iteration, iteration_stats)
            
            # Update progress bar
            postfix = {
                'buffer': buffer_size,
                'best_wr': f"{best_win_rate:.2%}"
            }
            if train_stats:
                postfix['loss'] = f"{train_stats['total_loss']:.4f}"
            if eval_stats:
                postfix['eval_wr'] = f"{eval_stats['eval_win_rate']:.2%}"
            iteration_pbar.set_postfix(postfix)
            
            # Checkpointing
            if iteration % config.CHECKPOINT_FREQUENCY == 0:
                checkpoint_path = os.path.join(
                    config.CHECKPOINT_DIR, f"checkpoint_iter_{iteration}.pth"
                )
                agent.save_checkpoint(checkpoint_path, iteration=iteration, best_win_rate=best_win_rate)
    
    except KeyboardInterrupt:
        print("\nTraining interrupted. Saving final checkpoint...")
        final_checkpoint = os.path.join(config.CHECKPOINT_DIR, "checkpoint_final.pth")
        agent.save_checkpoint(final_checkpoint, iteration=iteration, best_win_rate=best_win_rate)
        print(f"Final checkpoint saved: {final_checkpoint}")
    finally:
        iteration_pbar.close()
    
    print(f"\nTraining completed!")
    print(f"Statistics saved to: {stats_logger.log_file}")


if __name__ == "__main__":
    main()

