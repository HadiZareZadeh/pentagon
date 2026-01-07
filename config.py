"""
Configuration file for Pentago AlphaZero training.
Loads configuration from config.yaml file.
"""
import torch
import os
import yaml
from pathlib import Path


def load_config():
    """Load configuration from config.yaml file."""
    config_path = Path(__file__).parent / 'config.yaml'
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


# Load configuration
_config = load_config()

# Device configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Optimize PyTorch for CPU (utilize configured percentage of cores)
if not torch.cuda.is_available():
    # Set number of threads for CPU operations
    cpu_count = os.cpu_count() or 1
    num_workers_percent = _config['self_play'].get('num_workers_percent', 80) / 100.0
    num_threads = max(1, int(cpu_count * num_workers_percent))
    torch.set_num_threads(num_threads)
    torch.set_num_interop_threads(num_threads)
    os.environ['OMP_NUM_THREADS'] = str(num_threads)
    os.environ['MKL_NUM_THREADS'] = str(num_threads)

# Game configuration
BOARD_SIZE = _config['game']['board_size']
QUADRANT_SIZE = _config['game']['quadrant_size']
NUM_QUADRANTS = _config['game']['num_quadrants']
WIN_LENGTH = _config['game']['win_length']
ACTION_SIZE = _config['game']['action_size']

# Neural network configuration
NUM_RES_BLOCKS = _config['neural_network']['num_res_blocks']
NUM_FILTERS = _config['neural_network']['num_filters']
VALUE_HEAD_SIZE = _config['neural_network']['value_head_size']

# MCTS configuration
NUM_SIMULATIONS = _config['mcts']['num_simulations']
C_PUCT = _config['mcts']['c_puct']
DIRICHLET_ALPHA = _config['mcts']['dirichlet_alpha']
DIRICHLET_EPSILON = _config['mcts']['dirichlet_epsilon']
TEMPERATURE = _config['mcts']['temperature']
TEMPERATURE_THRESHOLD = _config['mcts']['temperature_threshold']

# Training configuration
LEARNING_RATE = _config['training']['learning_rate']
BATCH_SIZE = _config['training']['batch_size']
EPOCHS_PER_UPDATE = _config['training']['epochs_per_update']
WEIGHT_DECAY = _config['training']['weight_decay']
MOMENTUM = _config['training']['momentum']

# Self-play configuration
NUM_GAMES_PER_ITERATION = _config['self_play']['num_games_per_iteration']
NUM_ITERATIONS = _config['self_play']['num_iterations']
# Calculate NUM_WORKERS from percentage
num_workers_percent = _config['self_play'].get('num_workers_percent', 80) / 100.0
NUM_WORKERS = max(1, int((os.cpu_count() or 1) * num_workers_percent))

# Evaluation configuration
EVAL_GAMES = _config['evaluation']['eval_games']
EVAL_FREQUENCY = _config['evaluation']['eval_frequency']

# Checkpointing
CHECKPOINT_DIR = _config['checkpointing']['checkpoint_dir']
CHECKPOINT_FREQUENCY = _config['checkpointing']['checkpoint_frequency']
BEST_MODEL_PATH = _config['checkpointing']['best_model_path']

# Logging
LOG_DIR = _config['logging']['log_dir']
LOG_FREQUENCY = _config['logging']['log_frequency']

