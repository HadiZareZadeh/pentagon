"""
Evaluation script for Pentago AlphaZero agent.
"""
import os
import torch
import numpy as np
from tqdm import tqdm
from rl.agent import AlphaZeroAgent
from model.pentago_net import PentagoNet
from game.pentago import PentagoGame
import config


def evaluate_against_random(agent: AlphaZeroAgent, num_games: int = 100):
    """Evaluate agent against random player."""
    print(f"Evaluating against random player ({num_games} games)...")
    
    wins = 0
    losses = 0
    draws = 0
    game_lengths = []
    
    for game_idx in tqdm(range(num_games), desc="Evaluation games", unit="game"):
        agent.game.reset()
        move_count = 0
        
        while not agent.game.is_terminal():
            state = agent.game.get_state()
            valid_actions = agent.game.get_valid_actions()
            
            if len(valid_actions) == 0:
                break
            
            # Agent's move (deterministic) - agent is player 1
            if agent.game.current_player == 1:
                action = agent.mcts.get_action(
                    state, valid_actions, temperature=0.0, add_noise=False
                )
            else:  # Random opponent (player 2)
                action = np.random.choice(valid_actions)
            
            agent.game.step(action)
            move_count += 1
        
        # Determine result (agent is player 1)
        if agent.game.winner == 1:
            wins += 1
        elif agent.game.winner == 2:
            losses += 1
        else:
            draws += 1
        
        game_lengths.append(move_count)
    
    win_rate = wins / num_games
    avg_length = np.mean(game_lengths)
    
    print(f"\nResults:")
    print(f"  Wins: {wins}")
    print(f"  Losses: {losses}")
    print(f"  Draws: {draws}")
    print(f"  Win rate: {win_rate:.2%}")
    print(f"  Average game length: {avg_length:.1f} moves")
    
    return {
        'wins': wins,
        'losses': losses,
        'draws': draws,
        'win_rate': win_rate,
        'avg_length': avg_length
    }


def evaluate_against_previous(agent: AlphaZeroAgent, previous_model_path: str, num_games: int = 20):
    """Evaluate agent against previous model version."""
    print(f"Evaluating against previous model ({num_games} games)...")
    
    # Load previous model
    previous_agent = AlphaZeroAgent(device=config.DEVICE)
    previous_agent.load_checkpoint(previous_model_path)
    previous_agent.model.eval()
    
    wins = 0
    losses = 0
    draws = 0
    
    for _ in tqdm(range(num_games), desc="Evaluation games", unit="game"):
        agent.game.reset()
        
        while not agent.game.is_terminal():
            state = agent.game.get_state()
            valid_actions = agent.game.get_valid_actions()
            
            if len(valid_actions) == 0:
                break
            
            # Get action from current player
            if agent.game.current_player == 1:  # Agent's turn
                action = agent.mcts.get_action(
                    state, valid_actions, temperature=0.0, add_noise=False
                )
            else:  # Previous agent's turn
                action = previous_agent.mcts.get_action(
                    state, valid_actions, temperature=0.0, add_noise=False
                )
            
            agent.game.step(action)
        
        # Determine result from agent's perspective (agent is player 1)
        if agent.game.winner == 1:
            wins += 1
        elif agent.game.winner == 2:
            losses += 1
        else:
            draws += 1
    
    win_rate = wins / num_games
    
    print(f"\nResults:")
    print(f"  Wins: {wins}")
    print(f"  Losses: {losses}")
    print(f"  Draws: {draws}")
    print(f"  Win rate: {win_rate:.2%}")
    
    return {
        'wins': wins,
        'losses': losses,
        'draws': draws,
        'win_rate': win_rate
    }


def main():
    """Main evaluation function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate Pentago AlphaZero agent')
    parser.add_argument('--model', type=str, default=config.BEST_MODEL_PATH,
                       help='Path to model checkpoint')
    parser.add_argument('--num-games', type=int, default=100,
                       help='Number of games to play')
    parser.add_argument('--opponent', type=str, choices=['random', 'previous'],
                       default='random', help='Opponent type')
    parser.add_argument('--previous-model', type=str,
                       help='Path to previous model for comparison')
    
    args = parser.parse_args()
    
    # Load agent
    print(f"Loading model from {args.model}...")
    agent = AlphaZeroAgent(device=config.DEVICE)
    
    if os.path.exists(args.model):
        agent.load_checkpoint(args.model)
        print("Model loaded successfully!")
    else:
        print(f"Warning: Model file not found at {args.model}")
        print("Using untrained model for evaluation.")
    
    agent.model.eval()
    
    # Evaluate
    if args.opponent == 'random':
        evaluate_against_random(agent, num_games=args.num_games)
    elif args.opponent == 'previous':
        if args.previous_model is None:
            print("Error: --previous-model required for previous opponent")
            return
        evaluate_against_previous(agent, args.previous_model, num_games=args.num_games)


if __name__ == "__main__":
    import os
    main()

