# Pentago AlphaZero

A reinforcement learning system to train an AlphaZero-style agent to play Pentago on a 9x9 board with 3x3 rotation quadrants using parallel self-play and optimized CPU utilization.

## Overview

This project implements an AlphaZero-style training system for the Pentago game:
- **Game**: Pentago on 9x9 board with 9 rotation quadrants (3x3 grid of 3x3 quadrants)
- **Algorithm**: AlphaZero with Monte Carlo Tree Search (MCTS)
- **Neural Network**: Dual-head network (policy + value) with residual blocks
- **Training**: Self-play with supervised learning on MCTS-generated policies
- **Performance**: Parallel multiprocessing for self-play games, optimized for multi-core CPUs

## Features

- **Configuration UI**: Graphical interface for editing training hyperparameters
  - Preset configurations (Low, Medium, High, Recommended, Custom)
  - 2-column organized layout with scrolling
  - Real-time save/reload from `config.yaml`
- **Training UI**: Graphical interface with wxPython for training control and monitoring
  - Real-time statistics display during training
  - Start/Stop training controls
  - Best game visualization with playback controls (Start, Pause, Restart, Reload)
  - Real-time selection of best games across all iterations
- **Interactive Play UI**: Play against trained AI models with a graphical interface
  - Model selection and loading
  - Interactive 9x9 board with click-to-place pieces
  - Visual rotation buttons for each quadrant (clockwise/counter-clockwise)
  - Real-time AI thinking time tracking (current turn and total time)
  - Game status and move tracking
- **YAML Configuration**: Human-readable configuration file format
  - Easy to edit manually or via UI
  - Version control friendly
  - Automatic loading at runtime
- **Parallel Self-Play**: Utilizes multiple CPU cores for faster game generation
- **Resource Management**: Configurable resource usage (defaults to 80% of available resources)
- **Checkpoint System**: Save and resume training from checkpoints
- **Evaluation Tools**: Compare models against random players or previous versions
- **MCTS Integration**: AlphaZero-style Monte Carlo Tree Search with UCB1 selection
- **Visualization**: Board rendering and game history visualization utilities

## System Requirements

- Python 3.8+
- PyTorch 2.0+ (with CUDA support recommended for GPU)
- 8GB+ RAM (64GB recommended for optimal performance)
- Multi-core CPU (recommended: 8+ cores)

## Installation

1. **Install PyTorch with CUDA 12.9 support** (recommended for GPU):
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu129
```

2. **Install other dependencies**:
```bash
pip install -r requirements.txt
```

3. **Verify installation**:
```bash
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')"
```

## Quick Start

### Configuration Setup

Before training, you may want to configure hyperparameters:

**Using Configuration UI** (Recommended):
```bash
python config_ui.py
```

Select a preset or customize settings, then click "Save Configuration".

**Manual Configuration**:
Edit `config.yaml` directly with any text editor.

### Training with UI (Recommended)

Launch the training UI for an interactive training experience:
```bash
python training_ui.py
```

The UI provides:
- **Training Control**: Start/Stop buttons for training control
- **Real-time Statistics**: Live updates of training metrics including:
  - Current iteration and phase
  - Self-play statistics (wins, losses, draws, average game length)
  - Buffer size and training losses (policy, value, total)
  - Evaluation metrics (win rate, game lengths)
  - Best win rate achieved
- **Best Game Display**: Visualize the best game found so far with:
  - Animated board playback
  - Play/Pause/Restart controls
  - Reload button to update to the latest best game
  - Game information (iteration, length, outcome)

### Training via Command Line

Start training the agent from command line:
```bash
python train.py
```

**Resume from latest checkpoint**:
```bash
python train.py --resume
```

**Resume from specific checkpoint**:
```bash
python train.py --resume checkpoints/checkpoint_iter_100.pth
```

**Resume with specific iteration number**:
```bash
python train.py --resume checkpoints/checkpoint_iter_100.pth --resume-iteration 100
```

The training script will:
- Play parallel self-play games using multiple CPU cores
- Collect training data in an experience buffer
- Update the neural network periodically
- Evaluate performance and save checkpoints automatically
- Display progress and resource usage information

### Evaluation

**Evaluate against random player**:
```bash
python eval.py --opponent random --num-games 100
```

**Evaluate against previous model version**:
```bash
python eval.py --opponent previous --previous-model checkpoints/checkpoint_iter_100.pth --num-games 20
```

**Evaluate specific model**:
```bash
python eval.py --model checkpoints/best_model.pth --opponent random --num-games 50
```

### Playing Against AI

Play against a trained model using the interactive graphical interface:

```bash
python play.py
```

The play UI provides:
- **Model Selection**: Browse and load trained model checkpoints (`.pth` files)
- **Interactive Game Board**: Click to place pieces on the 9x9 board
- **Rotation Controls**: Visual buttons for each of the 9 quadrants with clockwise (↻) and counter-clockwise (↺) rotation options
- **Game Controls**:
  - New Game: Start a fresh game
  - Cancel Selection: Cancel current piece placement or rotation selection
- **Game Information**:
  - Current game status
  - Current player indicator
  - Move count
- **AI Thinking Time Tracking**:
  - Current Turn: Real-time elapsed time for the current AI move
  - Total Time: Cumulative thinking time across all AI moves in the game
- **Visual Feedback**:
  - Highlighted selected positions
  - Color-coded pieces (Red for player, Blue for AI)
  - Game over messages with winner announcement

#### How to Play

1. **Load a Model**: Click "Browse..." to select a trained model checkpoint, then click "Load Model"
2. **Start Game**: Click "New Game" to begin (player always goes first)
3. **Place a Piece**: Click an empty cell on the board to place your piece
4. **Select Rotation**: After placing a piece, rotation buttons appear. Click the clockwise (↻) or counter-clockwise (↺) button for any of the 9 quadrants (labeled Q0-Q8)
5. **Cancel Selection**: Right-click or use the "Cancel Selection" button to deselect
6. **Win Condition**: Get 5 pieces in a row (horizontal, vertical, or diagonal) to win!

#### Quadrant Layout

The board is divided into 9 quadrants arranged in a 3x3 grid:
```
Q0  Q1  Q2
Q3  Q4  Q5
Q6  Q7  Q8
```

Each quadrant can be rotated independently after placing a piece.

## Configuration

Configuration is managed through `config.yaml` file and can be edited either manually or using the configuration UI.

### Configuration UI (Recommended)

Launch the graphical configuration editor:
```bash
python config_ui.py
```

The configuration UI provides:
- **Preset Selection**: Choose from preset configurations:
  - **Low**: Fast training with minimal resources (100 sims, 25 games, small network)
  - **Medium**: Balanced settings (200 sims, 50 games, medium network)
  - **High**: Maximum quality (800 sims, 320 games, large network)
  - **Recommended**: Optimized default settings (400 sims, 100 games, balanced network)
  - **Custom**: Load and edit current configuration from `config.yaml`
- **2-Column Layout**: Organized sections for easy navigation
- **Scrollable Interface**: Access all configuration options with vertical scrolling
- **Save/Reload**: Save changes to `config.yaml` or reload from file

### Manual Configuration

Alternatively, you can edit `config.yaml` directly with any text editor. The configuration is organized into logical sections:

### Configuration Structure

The `config.yaml` file contains the following sections:

#### Game Configuration
- `board_size`: Board dimensions (default: 9)
- `quadrant_size`: Size of each quadrant (default: 3)
- `num_quadrants`: Number of rotation quadrants (default: 9)
- `win_length`: Pieces needed to win (default: 5)
- `action_size`: Total action space size (default: 1458)

#### Neural Network Configuration
- `num_res_blocks`: Number of residual blocks (default: 6)
- `num_filters`: Number of convolutional filters (default: 128)
- `value_head_size`: Size of value head hidden layer (default: 256)

#### MCTS Configuration
- `num_simulations`: Number of MCTS simulations per move (default: 400)
- `c_puct`: Exploration constant for UCB1 formula (default: 5.0)
- `dirichlet_alpha`: Dirichlet noise parameter for exploration (default: 0.3)
- `dirichlet_epsilon`: Dirichlet noise weight (default: 0.25)
- `temperature`: Temperature for action sampling during training (default: 1.0)
- `temperature_threshold`: Moves before switching to deterministic play (default: 10)

#### Training Configuration
- `learning_rate`: Learning rate for Adam optimizer (default: 0.001)
- `batch_size`: Batch size for training (default: 102)
- `epochs_per_update`: Training epochs per iteration (default: 5)
- `weight_decay`: L2 regularization (default: 1e-4)
- `momentum`: Momentum for optimizer (default: 0.9)

#### Self-Play Configuration
- `num_games_per_iteration`: Number of self-play games per training iteration (default: 100)
- `num_iterations`: Total number of training iterations (default: 500)
- `num_workers_percent`: Percentage of CPU cores to use for parallel self-play (default: 80)

#### Evaluation Configuration
- `eval_games`: Number of games for evaluation (default: 12)
- `eval_frequency`: Evaluate every N iterations (default: 10)

#### Checkpointing Configuration
- `checkpoint_dir`: Directory for saving checkpoints (default: 'checkpoints')
- `checkpoint_frequency`: Save checkpoint every N iterations (default: 10)
- `best_model_path`: Path for best model checkpoint (default: 'checkpoints/best_model.pth')

#### Logging Configuration
- `log_dir`: Directory for log files (default: 'logs')
- `log_frequency`: Log statistics every N iterations (default: 1)

**Note**: After editing `config.yaml`, the changes will be automatically loaded when you restart training. The `config.py` module loads configuration from `config.yaml` at import time.


## Project Structure

```
pentagon/
├── game/
│   ├── __init__.py
│   └── pentago.py          # Game environment (9x9 board, 9 rotation quadrants)
├── model/
│   ├── __init__.py
│   └── pentago_net.py      # Neural network architecture (policy + value heads)
├── rl/
│   ├── __init__.py
│   ├── agent.py            # AlphaZero agent (self-play, training, evaluation)
│   ├── mcts.py             # MCTS tree search implementation
│   ├── buffer.py           # Experience replay buffer
│   └── parallel_self_play.py  # Parallel multiprocessing for self-play
├── utils/
│   ├── __init__.py
│   ├── visualization.py    # Board rendering and game visualization
│   ├── action_utils.py     # Action encoding/decoding utilities
│   └── stats_logger.py     # Statistics logging utility
├── config.py               # Configuration loader (loads from config.yaml)
├── config.yaml             # Configuration file (YAML format)
├── config_ui.py            # Configuration UI editor (wxPython GUI)
├── train.py                # Training script with resume support (command-line)
├── training_ui.py          # Training UI application (wxPython GUI)
├── training_controller.py  # Training controller for UI (threaded training)
├── play.py                 # Interactive play UI - play against AI (wxPython GUI)
├── eval.py                 # Evaluation script
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Game Rules

- Players alternate placing pieces on a 9x9 board
- After placing a piece, a player must rotate one of 9 quadrants (3x3 grid of 3x3 quadrants)
- Quadrants can be rotated clockwise or counterclockwise
- First player to get 5 in a row (horizontal, vertical, or diagonal) wins
- If the board is full with no winner, the game is a draw

## Training Process

The training follows the AlphaZero algorithm:

1. **Self-Play**: Agent plays games against itself using MCTS
   - Uses parallel processing for faster game generation
   - Applies temperature-based action sampling for exploration
   - Collects (state, MCTS policy, game outcome) tuples

2. **Data Collection**: Store game histories in experience buffer
   - Each position stores the MCTS policy distribution
   - Outcomes are labeled from each player's perspective

3. **Training**: Update neural network via supervised learning
   - Train policy head to predict MCTS policy distributions
   - Train value head to predict game outcomes
   - Use Adam optimizer with learning rate scheduling

4. **Evaluation**: Periodically test against baseline opponents
   - Compare against random players
   - Compare against previous model versions
   - Track win rates and game statistics

5. **Checkpointing**: Save model weights periodically
   - Automatic checkpointing every N iterations
   - Save best model based on evaluation performance
   - Resume capability for long training runs

## Training UI Features

The training UI (`training_ui.py`) provides an interactive interface for monitoring and controlling the training process:

### Training Control Panel
- **Start Training**: Begin training from scratch or resume from latest checkpoint
- **Stop Training**: Gracefully stop training (stops at next phase boundary)
- **Status Display**: Real-time status indicator showing current phase and iteration

### Statistics Display
Real-time updates showing:
- **Iteration Information**: Current iteration number and phase (Self-play, Buffer update, Training, Evaluation)
- **Self-Play Statistics**: Wins, losses, draws, average game length, games completed
- **Training Metrics**: Buffer size, policy loss, value loss, total loss
- **Evaluation Results**: Win rate, wins/losses, average game length (when evaluation runs)
- **Best Performance**: Highest win rate achieved so far

### Best Game Display
- **Real-time Best Game Selection**: Automatically tracks and selects the best game from all iterations based on quality score (game length + outcome bonus)
- **Game Visualization**: Animated board display showing move-by-move progression
- **Playback Controls**:
  - **Start**: Begin playing the best game animation
  - **Pause/Resume**: Pause or resume the game playback
  - **Restart**: Restart the current game from the beginning
  - **Reload**: Update to and display the latest best game (real-time updates)
- **Game Information**: Displays iteration number, game length, and outcome (Win/Draw/Loss)

## Play UI Features

The play UI (`play.py`) provides an interactive interface for playing against trained AI models:

### Model Selection Panel
- **Browse**: Select a trained model checkpoint file (`.pth` files)
- **Load Model**: Load the selected model and initialize the AI agent
- **Status Indicator**: Shows whether a model is loaded successfully or not

### Interactive Game Board
- **Click-to-Place**: Click any empty cell to place your piece
- **Visual Feedback**: Selected positions are highlighted in yellow
- **Board Visualization**: Color-coded pieces (Red for player, Blue for AI)
- **Real-time Updates**: Board updates immediately after each move

### Rotation Controls
- **Quadrant Buttons**: Visual buttons for each of the 9 quadrants (Q0-Q8)
- **Direction Buttons**: Each quadrant has two buttons:
  - **Clockwise (↻)**: Rotate the quadrant clockwise
  - **Counter-clockwise (↺)**: Rotate the quadrant counter-clockwise
- **Auto-Show/Hide**: Rotation buttons automatically appear after placing a piece and hide after selection
- **Cancel Option**: Right-click or use "Cancel Selection" button to cancel placement

### Game Controls
- **New Game**: Start a fresh game (requires loaded model)
- **Cancel Selection**: Cancel current piece placement or rotation selection

### Game Information Display
- **Game Status**: Shows current game state (In Progress, Game Over, etc.)
- **Current Player**: Indicates whose turn it is (You/AI)
- **Move Count**: Number of moves played in the current game

### AI Thinking Time Tracking
- **Current Turn Time**: Real-time display of elapsed time for the current AI move (updates every 100ms)
- **Total Time**: Cumulative thinking time across all AI moves in the game
- **Color-Coded**: Blue for current turn time, purple for total time

### Game Flow
1. User always plays as Player 1 (Red pieces), AI plays as Player 2 (Blue pieces)
2. User goes first by default
3. After each user move, AI automatically makes its move
4. Game ends when a player gets 5 in a row or the board is full (draw)
5. Winner announcement and game over message displayed

## Performance Considerations

### Resource Usage
- **Default**: Uses 80% of available CPU cores to leave headroom for OS and other processes
- **Memory**: Batch size and buffer size can be adjusted based on available RAM
- **Parallel Processing**: Automatically falls back to sequential if multiprocessing fails

### Optimization Tips
- Increase `num_simulations` for stronger play (slower)
- Increase `num_games_per_iteration` for more training data (slower)
- Adjust `batch_size` based on available RAM
- Reduce `num_workers_percent` if system becomes unresponsive
- Use preset configurations: "Low" for speed, "High" for quality, "Recommended" for balance

### Windows Users
- Multiprocessing uses 'spawn' method (slower than 'fork' on Linux/Mac)
- Sequential fallback is available if parallel processing has issues
- Performance is still good with multi-core CPUs

## Troubleshooting

**Out of Memory Errors**:
- Reduce `batch_size` in `config.yaml` (or use config UI)
- Reduce `num_games_per_iteration`
- Reduce `num_workers_percent`

**Training Too Slow**:
- Ensure parallel processing is enabled (check `num_workers_percent > 0`)
- Reduce `num_simulations` in config (faster but weaker play)
- Use GPU if available (device is auto-detected, CUDA will be used if available)
- Select "Low" preset in config UI for faster training

**Checkpoint Issues**:
- Ensure `checkpoints/` directory exists and is writable
- Check disk space availability
- Verify checkpoint file integrity before resuming

**Multiprocessing Errors**:
- System automatically falls back to sequential processing
- Check Python version (3.8+ required)
- On Windows, ensure script is run from command line (not IDLE)

**UI Not Starting**:
- Ensure wxPython is installed: `pip install wxPython>=4.2.0`
- Check that all dependencies are installed: `pip install -r requirements.txt`
- On Linux, may need additional packages: `sudo apt-get install python3-wxgtk4.0` (Ubuntu/Debian)

**Training UI Issues**:
- Stop button stops at next phase boundary (not immediately during self-play/training phases)
- If UI becomes unresponsive, training continues in background thread
- Close UI window to stop training gracefully

## License

MIT License

## Acknowledgments

- Inspired by AlphaZero algorithm (DeepMind)
- Pentago game variant implementation
- PyTorch deep learning framework
