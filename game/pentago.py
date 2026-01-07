"""
Pentago game environment for 9x9 board with 3x3 rotation quadrants.
"""
import numpy as np
from typing import List, Tuple, Optional, Dict
from copy import deepcopy


class PentagoGame:
    """
    Pentago game on a 9x9 board with 9 rotation quadrants (3x3 grid of 3x3 quadrants).
    Players place pieces and rotate quadrants. First to get 5 in a row wins.
    """
    
    def __init__(self):
        self.board_size = 9
        self.quadrant_size = 3
        self.num_quadrants = 9  # 3x3 grid of quadrants
        self.win_length = 5
        self.reset()
    
    def reset(self) -> np.ndarray:
        """Reset the game to initial state."""
        self.board = np.zeros((self.board_size, self.board_size), dtype=np.int32)
        self.current_player = 1  # Player 1 starts
        self.game_over = False
        self.winner = 0  # 0 = no winner, 1 = player1, 2 = player2, -1 = draw
        self.move_count = 0
        return self.get_state()
    
    def get_state(self) -> np.ndarray:
        """Get current board state."""
        return self.board.copy()
    
    def get_canonical_state(self) -> np.ndarray:
        """
        Get canonical state from current player's perspective.
        Returns board where current player is always 1, opponent is 2.
        """
        if self.current_player == 1:
            return self.board.copy()
        else:
            # Flip player pieces: 1->2, 2->1
            canonical = self.board.copy()
            canonical[self.board == 1] = 3
            canonical[self.board == 2] = 1
            canonical[canonical == 3] = 2
            return canonical
    
    def get_valid_actions(self) -> List[int]:
        """
        Get list of valid action indices.
        Action encoding: (row * 9 + col) * 18 + quadrant * 2 + direction
        - row, col: 0-8 (placement position)
        - quadrant: 0-8 (which 3x3 quadrant to rotate)
        - direction: 0=clockwise, 1=counterclockwise
        Total actions: 9*9*9*2 = 1458
        """
        valid_actions = []
        
        # Find all empty positions
        empty_positions = np.argwhere(self.board == 0)
        
        for row, col in empty_positions:
            # For each empty position, try all rotation combinations
            for quadrant in range(self.num_quadrants):
                for direction in [0, 1]:  # 0=clockwise, 1=counterclockwise
                    action = self._encode_action(row, col, quadrant, direction)
                    valid_actions.append(action)
        
        return valid_actions
    
    def _encode_action(self, row: int, col: int, quadrant: int, direction: int) -> int:
        """Encode action as single integer."""
        # Action: (row * 9 + col) * 18 + quadrant * 2 + direction
        return (row * 9 + col) * 18 + quadrant * 2 + direction
    
    def _decode_action(self, action: int) -> Tuple[int, int, int, int]:
        """Decode action integer to (row, col, quadrant, direction)."""
        direction = action % 2
        action //= 2
        quadrant = action % 9
        action //= 9
        col = action % 9
        row = action // 9
        return row, col, quadrant, direction
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute an action.
        Returns: (next_state, reward, done, info)
        """
        if self.game_over:
            raise ValueError("Game is over. Call reset() to start a new game.")
        
        row, col, quadrant, direction = self._decode_action(action)
        
        # Validate action
        if self.board[row, col] != 0:
            raise ValueError(f"Position ({row}, {col}) is already occupied")
        
        # Place piece
        self.board[row, col] = self.current_player
        self.move_count += 1
        
        # Rotate quadrant
        self._rotate_quadrant(quadrant, direction)
        
        # Check for win
        winner = self._check_winner()
        if winner > 0:
            self.game_over = True
            self.winner = winner
            reward = 1.0 if winner == self.current_player else -1.0
        elif self._is_board_full():
            self.game_over = True
            self.winner = -1  # Draw
            reward = 0.0
        else:
            reward = 0.0
        
        # Switch player
        self.current_player = 3 - self.current_player  # 1->2, 2->1
        
        info = {
            'winner': self.winner,
            'move_count': self.move_count
        }
        
        return self.get_state(), reward, self.game_over, info
    
    def _rotate_quadrant(self, quadrant: int, direction: int):
        """
        Rotate a quadrant clockwise (direction=0) or counterclockwise (direction=1).
        Quadrants are numbered 0-8 in row-major order:
        0 1 2
        3 4 5
        6 7 8
        """
        # Calculate quadrant boundaries
        q_row = quadrant // 3
        q_col = quadrant % 3
        start_row = q_row * 3
        start_col = q_col * 3
        
        # Extract quadrant
        quadrant_board = self.board[start_row:start_row+3, start_col:start_col+3].copy()
        
        # Rotate
        if direction == 0:  # Clockwise
            rotated = np.rot90(quadrant_board, k=-1)
        else:  # Counterclockwise
            rotated = np.rot90(quadrant_board, k=1)
        
        # Place back
        self.board[start_row:start_row+3, start_col:start_col+3] = rotated
    
    def _check_winner(self) -> int:
        """Check if there's a winner. Returns 0 (no winner), 1 (player1), or 2 (player2)."""
        for player in [1, 2]:
            if self._has_five_in_row(player):
                return player
        return 0
    
    def _has_five_in_row(self, player: int) -> bool:
        """Check if player has 5 in a row (horizontal, vertical, or diagonal)."""
        board = (self.board == player).astype(int)
        
        # Check horizontal
        for row in range(self.board_size):
            for col in range(self.board_size - self.win_length + 1):
                if np.sum(board[row, col:col+self.win_length]) == self.win_length:
                    return True
        
        # Check vertical
        for row in range(self.board_size - self.win_length + 1):
            for col in range(self.board_size):
                if np.sum(board[row:row+self.win_length, col]) == self.win_length:
                    return True
        
        # Check main diagonal (top-left to bottom-right)
        for row in range(self.board_size - self.win_length + 1):
            for col in range(self.board_size - self.win_length + 1):
                if np.sum([board[row+i, col+i] for i in range(self.win_length)]) == self.win_length:
                    return True
        
        # Check anti-diagonal (top-right to bottom-left)
        for row in range(self.board_size - self.win_length + 1):
            for col in range(self.win_length - 1, self.board_size):
                if np.sum([board[row+i, col-i] for i in range(self.win_length)]) == self.win_length:
                    return True
        
        return False
    
    def _is_board_full(self) -> bool:
        """Check if board is full."""
        return bool(np.all(self.board != 0))
    
    def is_terminal(self) -> bool:
        """Check if game is over."""
        return self.game_over
    
    def get_reward(self, player: int) -> float:
        """
        Get reward for a player.
        Returns: 1.0 for win, -1.0 for loss, 0.0 for draw or ongoing game.
        """
        if not self.game_over:
            return 0.0
        
        if self.winner == -1:  # Draw
            return 0.0
        elif self.winner == player:
            return 1.0
        else:
            return -1.0
    
    def copy(self):
        """Create a deep copy of the game state."""
        new_game = PentagoGame()
        new_game.board = self.board.copy()
        new_game.current_player = self.current_player
        new_game.game_over = self.game_over
        new_game.winner = self.winner
        new_game.move_count = self.move_count
        return new_game
    
    def get_action_size(self) -> int:
        """Get total number of possible actions."""
        return 9 * 9 * 9 * 2  # 1458 actions

