"""
Training controller that runs training in a separate thread and provides real-time updates.
"""
import threading
import queue
import time
import os
import torch
import numpy as np
from typing import Optional, Dict, Any, List, Tuple, Callable
from rl.agent import AlphaZeroAgent
from model.pentago_net import PentagoNet
from utils.stats_logger import StatsLogger
import config


class TrainingController:
    """Controller for running training in a separate thread with real-time stats tracking."""
    
    def __init__(self):
        self.agent: Optional[AlphaZeroAgent] = None
        self.stats_logger = StatsLogger()
        self.training_thread: Optional[threading.Thread] = None
        self.is_training = False
        self.should_stop_event = threading.Event()  # Use Event for better signaling
        
        # Real-time stats queue for UI updates
        self.stats_queue = queue.Queue()
        
        # Best game tracking
        self.best_games: List[Dict[str, Any]] = []  # List of {iteration, game_history, outcome, metadata}
        self.best_game_lock = threading.Lock()
        
        # Callbacks
        self.on_stats_update: Optional[Callable] = None
        self.on_game_update: Optional[Callable] = None
        
        # Current iteration progress
        self.current_iteration = 0
        self.current_phase = "Idle"
        self.current_best_win_rate = 0.0  # Track best win rate for saving
        
    def _find_latest_checkpoint(self) -> Optional[str]:
        """Find the latest checkpoint file."""
        if not os.path.exists(config.CHECKPOINT_DIR):
            return None
        
        checkpoint_files = []
        for filename in os.listdir(config.CHECKPOINT_DIR):
            if filename.endswith('.pth'):
                filepath = os.path.join(config.CHECKPOINT_DIR, filename)
                mtime = os.path.getmtime(filepath)
                checkpoint_files.append((mtime, filepath, filename))
        
        if not checkpoint_files:
            return None
        
        checkpoint_files.sort(reverse=True)
        return checkpoint_files[0][1]
    
    def _training_loop(self, start_iteration: int = 0):
        """Main training loop running in separate thread."""
        try:
            # Initialize agent if it doesn't exist (e.g., if model was loaded)
            if self.agent is None:
                self.agent = AlphaZeroAgent(device=config.DEVICE)
                
                # Try to load best_win_rate from best_model.pth file (read without loading model weights)
                best_win_rate = 0.0
                if os.path.exists(config.BEST_MODEL_PATH):
                    try:
                        checkpoint = torch.load(config.BEST_MODEL_PATH, map_location='cpu')
                        if checkpoint.get('best_win_rate') is not None:
                            best_win_rate = checkpoint['best_win_rate']
                            self.current_best_win_rate = best_win_rate
                    except Exception:
                        pass  # Best model file might be corrupted or incompatible, ignore
                
                # Resume from checkpoint if needed (only if agent was just created and start_iteration > 0)
                # This loads the model weights from the checkpoint
                if start_iteration > 0:
                    checkpoint_path = self._find_latest_checkpoint()
                    if checkpoint_path and os.path.exists(checkpoint_path):
                        try:
                            checkpoint_info = self.agent.load_checkpoint(checkpoint_path)
                            # Only update best_win_rate if we didn't get it from best_model.pth
                            # or if checkpoint has a higher value
                            if checkpoint_info.get('best_win_rate') is not None:
                                checkpoint_best_wr = checkpoint_info['best_win_rate']
                                if checkpoint_best_wr > best_win_rate:
                                    best_win_rate = checkpoint_best_wr
                                    self.current_best_win_rate = best_win_rate
                        except Exception:
                            pass  # Checkpoint might be incompatible, ignore
            else:
                # Agent already exists (e.g., from load_model), use current best_win_rate
                best_win_rate = self.current_best_win_rate
            
            iteration = start_iteration
            current_iteration_stats = {}
            
            while not self.should_stop_event.is_set() and iteration < config.NUM_ITERATIONS:
                iteration += 1
                self.current_iteration = iteration
                
                # Update phase
                self.current_phase = "Self-play"
                self._emit_stats({
                    'iteration': iteration,
                    'phase': 'Self-play',
                    'phase_progress': 0,
                    'best_win_rate': best_win_rate,
                    **current_iteration_stats
                })
                
                # Self-play
                if self.should_stop_event.is_set():
                    break
                    
                game_histories = self.agent.self_play(
                    num_games=config.NUM_GAMES_PER_ITERATION,
                    temperature=config.TEMPERATURE,
                    temperature_threshold=config.TEMPERATURE_THRESHOLD
                )
                
                # Track best games from this iteration
                self._update_best_games(iteration, game_histories)
                
                # Calculate self-play stats
                self_play_wins = sum(1 for _, outcome in game_histories if outcome > 0)
                self_play_losses = sum(1 for _, outcome in game_histories if outcome < 0)
                self_play_draws = sum(1 for _, outcome in game_histories if outcome == 0)
                avg_game_length = np.mean([len(gh) for gh, _ in game_histories])
                
                current_iteration_stats = {
                    'buffer_size': len(self.agent.buffer),
                    'self_play_wins': int(self_play_wins),
                    'self_play_losses': int(self_play_losses),
                    'self_play_draws': int(self_play_draws),
                    'avg_game_length': float(avg_game_length),
                    'games_completed': len(game_histories),
                    'total_games': config.NUM_GAMES_PER_ITERATION
                }
                
                self.current_phase = "Buffer update"
                self._emit_stats({
                    'iteration': iteration,
                    'phase': 'Buffer update',
                    **current_iteration_stats
                })
                
                # Add games to buffer
                for game_history, outcome in game_histories:
                    if self.should_stop_event.is_set():
                        break
                    self.agent.buffer.add_game(game_history, outcome)
                
                buffer_size = len(self.agent.buffer)
                current_iteration_stats['buffer_size'] = buffer_size
                
                # Train network
                train_stats = None
                if buffer_size >= config.BATCH_SIZE and not self.should_stop_event.is_set():
                    self.current_phase = "Training"
                    self._emit_stats({
                        'iteration': iteration,
                        'phase': 'Training',
                        **current_iteration_stats
                    })
                    
                    train_stats = self.agent.train(
                        epochs=config.EPOCHS_PER_UPDATE,
                        batch_size=config.BATCH_SIZE
                    )
                    
                    current_iteration_stats.update({
                        'policy_loss': float(train_stats['policy_loss']),
                        'value_loss': float(train_stats['value_loss']),
                        'total_loss': float(train_stats['total_loss'])
                    })
                
                # Evaluation
                eval_stats = None
                if iteration % config.EVAL_FREQUENCY == 0 and not self.should_stop_event.is_set():
                    self.current_phase = "Evaluation"
                    self._emit_stats({
                        'iteration': iteration,
                        'phase': 'Evaluation',
                        **current_iteration_stats
                    })
                    
                    wins = 0
                    eval_game_lengths = []
                    for eval_idx in range(config.EVAL_GAMES):
                        if self.should_stop_event.is_set():
                            break
                        self.agent.game.reset()
                        move_count = 0
                        while not self.agent.game.is_terminal():
                            state = self.agent.game.get_state()
                            valid_actions = self.agent.game.get_valid_actions()
                            if len(valid_actions) == 0:
                                break
                            
                            if self.agent.game.current_player == 1:
                                action = self.agent.mcts.get_action(
                                    state, valid_actions, temperature=0.0, add_noise=False
                                )
                            else:
                                action = np.random.choice(valid_actions)
                            
                            self.agent.game.step(action)
                            move_count += 1
                        
                        if self.agent.game.winner == 1:
                            wins += 1
                        eval_game_lengths.append(move_count)
                    
                    win_rate = wins / config.EVAL_GAMES if config.EVAL_GAMES > 0 else 0.0
                    eval_stats = {
                        'eval_wins': wins,
                        'eval_losses': config.EVAL_GAMES - wins,
                        'eval_win_rate': win_rate,
                        'eval_avg_game_length': np.mean(eval_game_lengths) if eval_game_lengths else 0.0
                    }
                    current_iteration_stats.update(eval_stats)
                    
                    # Save best model
                    if win_rate > best_win_rate:
                        best_win_rate = win_rate
                        self.current_best_win_rate = best_win_rate
                        self.agent.save_checkpoint(
                            config.BEST_MODEL_PATH,
                            iteration=iteration,
                            best_win_rate=best_win_rate
                        )
                
                current_iteration_stats['best_win_rate'] = best_win_rate
                
                # Log statistics
                iteration_stats = {
                    'buffer_size': buffer_size,
                    'self_play_wins': current_iteration_stats['self_play_wins'],
                    'self_play_losses': current_iteration_stats['self_play_losses'],
                    'self_play_draws': current_iteration_stats['self_play_draws'],
                    'avg_game_length': current_iteration_stats['avg_game_length'],
                    'best_win_rate': best_win_rate
                }
                
                if train_stats:
                    iteration_stats.update({
                        'policy_loss': current_iteration_stats['policy_loss'],
                        'value_loss': current_iteration_stats['value_loss'],
                        'total_loss': current_iteration_stats['total_loss']
                    })
                
                if eval_stats:
                    iteration_stats.update(eval_stats)
                
                self.stats_logger.log_iteration(iteration, iteration_stats)
                
                # Emit final iteration stats
                self.current_phase = "Completed"
                self._emit_stats({
                    'iteration': iteration,
                    'phase': 'Completed',
                    **current_iteration_stats
                })
                
                # Auto-save checkpoint every N iterations
                if iteration % config.CHECKPOINT_FREQUENCY == 0 and not self.should_stop_event.is_set():
                    # Ensure checkpoint directory exists
                    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
                    checkpoint_path = os.path.join(
                        config.CHECKPOINT_DIR, f"checkpoint_iter_{iteration}.pth"
                    )
                    self.agent.save_checkpoint(
                        checkpoint_path,
                        iteration=iteration,
                        best_win_rate=best_win_rate
                    )
            
            # Training completed
            self.current_phase = "Idle"
            self._emit_stats({
                'iteration': iteration,
                'phase': 'Training Complete',
                'completed': True
            })
            
        except Exception as e:
            self.current_phase = "Error"
            self._emit_stats({
                'phase': 'Error',
                'error': str(e),
                'error_type': type(e).__name__
            })
        finally:
            self.is_training = False
            self.current_phase = "Idle"
    
    def _update_best_games(self, iteration: int, game_histories: List[Tuple[List[Tuple[np.ndarray, np.ndarray]], float]]):
        """Update best games list with games from current iteration."""
        with self.best_game_lock:
            for game_history, outcome in game_histories:
                # Calculate game quality score
                # For now, use game length as quality metric (longer games = more interesting)
                # Could also consider outcome (wins > draws > losses)
                quality_score = len(game_history)  # Simple: length as quality
                if outcome > 0:
                    quality_score += 10  # Bonus for wins
                elif outcome == 0:
                    quality_score += 5   # Bonus for draws
                
                game_data = {
                    'iteration': iteration,
                    'game_history': game_history,
                    'outcome': outcome,
                    'length': len(game_history),
                    'quality_score': quality_score,
                    'timestamp': time.time()
                }
                
                self.best_games.append(game_data)
            
            # Keep top 100 best games (sorted by quality score)
            self.best_games.sort(key=lambda x: x['quality_score'], reverse=True)
            if len(self.best_games) > 100:
                self.best_games = self.best_games[:100]
            
            # Notify UI of best game update
            if self.best_games and self.on_game_update:
                best_game = self.best_games[0]
                self.on_game_update(best_game)
    
    def _emit_stats(self, stats: Dict[str, Any]):
        """Emit stats update to queue and callback."""
        try:
            self.stats_queue.put(stats, block=False)
        except queue.Full:
            pass  # Queue full, skip this update
        
        if self.on_stats_update:
            try:
                self.on_stats_update(stats)
            except Exception as e:
                print(f"Error in stats callback: {e}")
    
    def start_training(self, start_iteration: int = 0):
        """Start training in a separate thread."""
        if self.is_training:
            return False
        
        self.is_training = True
        self.should_stop_event.clear()  # Clear the stop event
        self.training_thread = threading.Thread(
            target=self._training_loop,
            args=(start_iteration,),
            daemon=True
        )
        self.training_thread.start()
        return True
    
    def stop_training(self):
        """Stop training gracefully."""
        if self.is_training:
            self.should_stop_event.set()  # Set the stop event
            # Also update phase immediately for UI feedback
            self.current_phase = "Stopping..."
    
    def get_best_game(self) -> Optional[Dict[str, Any]]:
        """Get the current best game."""
        with self.best_game_lock:
            if self.best_games:
                # Return a copy (shallow copy is fine since we only read the data)
                best_game = self.best_games[0]
                return {
                    'iteration': best_game['iteration'],
                    'game_history': best_game['game_history'],  # Reference is fine for display
                    'outcome': best_game['outcome'],
                    'length': best_game['length'],
                    'quality_score': best_game['quality_score'],
                    'timestamp': best_game['timestamp']
                }
        return None
    
    def get_stats_update(self, timeout: float = 0.1) -> Optional[Dict[str, Any]]:
        """Get latest stats update from queue."""
        try:
            return self.stats_queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def get_current_status(self) -> Dict[str, Any]:
        """Get current training status."""
        return {
            'is_training': self.is_training,
            'iteration': self.current_iteration,
            'phase': self.current_phase
        }
    
    def save_model(self, filepath: str) -> str:
        """
        Save the current model to a file.
        Args:
            filepath: Path where to save the model
        Returns:
            Actual filepath used (may be modified if best_model.pth pattern)
        """
        if self.agent is None:
            raise ValueError("No agent available. Start training first.")
        
        # Modify filename if it matches best_model.pth pattern
        dir_path = os.path.dirname(filepath) or '.'
        filename = os.path.basename(filepath)
        
        if filename == 'best_model.pth':
            # Create filename with config parameters
            new_filename = f"best_model_{config.NUM_RES_BLOCKS}_{config.NUM_FILTERS}_{config.VALUE_HEAD_SIZE}.pth"
            filepath = os.path.join(dir_path, new_filename)
        
        try:
            self.agent.save_checkpoint(
                filepath,
                iteration=self.current_iteration,
                best_win_rate=self.current_best_win_rate
            )
            return filepath
        except Exception as e:
            print(f"Error saving model: {e}")
            raise
    
    def load_model(self, filepath: str) -> Optional[Dict[str, Any]]:
        """
        Load a model from a file.
        Args:
            filepath: Path to the model file
        Returns:
            Dictionary with checkpoint info (iteration, best_win_rate, config, config_mismatch) or None if failed
        """
        try:
            # Create agent if it doesn't exist
            if self.agent is None:
                self.agent = AlphaZeroAgent(device=config.DEVICE)
            
            checkpoint_info = self.agent.load_checkpoint(filepath)
            
            # Check config compatibility
            saved_config = checkpoint_info.get('config')
            config_mismatch = None
            if saved_config:
                current_config = {
                    'board_size': config.BOARD_SIZE,
                    'action_size': config.ACTION_SIZE,
                    'num_res_blocks': config.NUM_RES_BLOCKS,
                    'num_filters': config.NUM_FILTERS,
                    'value_head_size': config.VALUE_HEAD_SIZE,
                }
                
                mismatches = []
                for key in ['board_size', 'action_size', 'num_res_blocks', 'num_filters', 'value_head_size']:
                    if saved_config.get(key) != current_config[key]:
                        mismatches.append(f"{key}: saved={saved_config.get(key)}, current={current_config[key]}")
                
                if mismatches:
                    config_mismatch = mismatches
            else:
                # Old checkpoint format without config - assume mismatch
                config_mismatch = ["Checkpoint does not contain config information (old format)"]
            
            checkpoint_info['config_mismatch'] = config_mismatch
            
            # Update current iteration and best win rate if available
            if checkpoint_info.get('iteration') is not None:
                self.current_iteration = checkpoint_info['iteration']
            if checkpoint_info.get('best_win_rate') is not None:
                self.current_best_win_rate = checkpoint_info['best_win_rate']
            
            return checkpoint_info
        except Exception as e:
            print(f"Error loading model: {e}")
            return None

