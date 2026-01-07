---
name: Pentago RL Training System
overview: Build a complete reinforcement learning system to train a model to play Pentago on a 9x9 board with 3x3 rotation quadrants, including game environment, neural network model, training pipeline, and evaluation tools.
todos: []
---

# Pentago RL Tra

ining System

## Overview

Train a reinforcement learning model to play Pentago on a 9x9 board with 3x3 rotation quadrants. The system will include a game environment, neural network model, training pipeline, and evaluation tools.

## Architecture

```mermaid
graph TD
    A[Game Environment] --> B[MCTS Tree Search]
    B --> C[Neural Network]
    C --> D[Policy/Value Head]
    B --> E[Self-Play]
    E --> F[Experience Buffer]
    F --> G[Training Loop]
    G --> C
    H[Evaluation] --> A
    B --> I[Action Selection]
    I --> A
```

## Implementation Plan

### 1. Game Environment (`game/pentago.py`)

- **Board representation**: 9x9 numpy array (0=empty, 1=player1, 2=player2)

- **Game state**: Track current player, game over status, winner

- **Actions**: 

- Place piece at (row, col) position

- Rotate one of 9 quadrants (3x3 grid of quadrants) clockwise/counterclockwise

- **Win detection**: Check for 5-in-a-row (horizontal, vertical, diagonal)

- **Legal moves**: Generate all valid (place, rotate) action pairs

- **Game interface**: `step(action)`, `reset()`, `get_valid_actions()`, `is_terminal()`, `get_reward()`

### 2. Neural Network Model (`model/pentago_net.py`)

- **Architecture**: 
- Input: 9x9 board state + current player indicator

- Convolutional layers for spatial pattern recognition

- Dual heads: policy (action probabilities) and value (win probability)

- **Framework**: PyTorch (recommended for RL)
- **Outputs**:

- Policy head: Probability distribution over all valid actions
- Value head: Scalar value estimate [-1, 1]

### 3. MCTS Tree Search (`rl/mcts.py`)

- **Algorithm**: AlphaZero-style Monte Carlo Tree Search

- **Features**:

- Self-play capability
- Experience collection

- Policy/value updates

- **Action selection**: Sample from policy distribution during training, argmax during evaluation

### 4. Reinforcement Learning Agent (`rl/agent.py`)

- **Algorithm**: AlphaZero-style with MCTS

- **Features**:
  - Self-play using MCTS-guided action selection
  - Experience collection: (state, MCTS policy distribution, game outcome)
  - Policy/value network updates via supervised learning
  - Action selection: Sample from MCTS policy during training, argmax during evaluation

### 5. Training Pipeline (`train.py`)

- **AlphaZero training loop**:

  1. Self-play: Agent uses MCTS to play games against itself
  2. Data collection: Store (state, MCTS policy, game outcome) for each position
  3. Training: Update neural network to predict MCTS policy and game outcome
  4. Evaluation: Periodically test against previous model version

- **Hyperparameters**: 
  - MCTS: num_simulations, c_puct (exploration constant), dirichlet_alpha, dirichlet_epsilon
  - Training: learning_rate, batch_size, epochs_per_update, weight_decay
  - Self-play: temperature (for action sampling), num_games_per_iteration

- **Checkpointing**: Save model weights periodically, keep best model
- **Logging**: Track win rates, policy/value loss, training progress, MCTS statistics

### 6. Experience Buffer (`rl/buffer.py`)

- Store (state, MCTS_policy_distribution, game_outcome) tuples
- MCTS policy: Probability distribution over actions from tree search
- Game outcome: Final reward from player's perspective (+1 win, -1 loss, 0 draw)
- Support sampling batches for training
- Handle variable-length game episodes
- Optional: Prioritized experience replay or uniform sampling

### 7. Evaluation Tools (`eval.py`)

- **Metrics**: 

- Win rate against random player

- Win rate against previous model version
- Average game length

- **Visualization**: Display game states, action probabilities

### 8. Configuration (`config.py`)

- Centralized hyperparameters

- Model architecture settings

- Training schedule parameters

### 9. Utilities (`utils/`)

- **Board visualization**: Render game state

- **Action encoding/decoding**: Convert between action indices and (place, rotate) pairs

- **Game statistics**: Track performance metrics

## File Structure

```javascript
pentagon/
├── game/
│   └── pentago.py          # Game environment
├── model/
│   └── pentago_net.py      # Neural network architecture
├── rl/
│   ├── agent.py            # AlphaZero agent
│   ├── mcts.py             # MCTS tree search
│   └── buffer.py           # Experience buffer
├── utils/
│   ├── visualization.py    # Board rendering
│   └── action_utils.py     # Action encoding/decoding
├── config.py               # Configuration
├── train.py                # Training script
├── eval.py                 # Evaluation script
└── requirements.txt        # Dependencies
```

## Key Design Decisions

1. **Action space**: Each action is a tuple (place_position, rotate_quadrant, rotate_direction). Encode as single integer index for neural network output.

2. **State representation**: 3-channel input (empty cells, player1 pieces, player2 pieces) or 2-channel (player1, player2) with current player indicator. Use canonical form (always from current player's perspective).

3. **Reward shaping**: +1 for win, -1 for loss, 0 for draw. No intermediate rewards (pure AlphaZero approach).

4. **Training strategy**: 

   - Self-play: Both players use same model with MCTS
   - Data augmentation: Rotate/flip board states for symmetry
   - Training: Supervised learning to match MCTS policy and predict game outcome
   - Evaluation: Play against previous model checkpoint to track improvement

5. **MCTS specifics**:

   - UCB1 formula: `Q(s,a) + c_puct * P(s,a) * sqrt(sum(N(s,b))) / (1 + N(s,a))`
   - Dirichlet noise added to root node prior for exploration
   - Policy targets: MCTS visit counts normalized to probability distribution

## Dependencies

- PyTorch
- NumPy
- Matplotlib (for visualization)