"""
Visualization utilities for Pentago game.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle, Circle
from typing import List, Optional


def render_board(board: np.ndarray, ax: Optional[Axes] = None, 
                 title: str = "Pentago Board", show_quadrants: bool = True) -> Axes:
    """
    Render the Pentago board.
    Args:
        board: 9x9 numpy array (0=empty, 1=player1, 2=player2)
        ax: Matplotlib axes (if None, creates new figure)
        title: Plot title
        show_quadrants: Whether to show quadrant boundaries
    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 8))
    
    # Type assertion: ax is guaranteed to be Axes at this point
    assert ax is not None
    ax.clear()
    ax.set_xlim(-0.5, 8.5)
    ax.set_ylim(-0.5, 8.5)
    ax.set_aspect('equal')
    ax.invert_yaxis()  # So row 0 is at top
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Draw grid
    for i in range(10):
        ax.axhline(i - 0.5, color='gray', linewidth=0.5)
        ax.axvline(i - 0.5, color='gray', linewidth=0.5)
    
    # Draw quadrant boundaries (thicker lines)
    if show_quadrants:
        for i in [3, 6]:
            ax.axhline(i - 0.5, color='black', linewidth=2)
            ax.axvline(i - 0.5, color='black', linewidth=2)
    
    # Draw pieces
    for row in range(9):
        for col in range(9):
            if board[row, col] == 1:
                circle = Circle((col, row), 0.35, color='red', zorder=3)
                ax.add_patch(circle)
            elif board[row, col] == 2:
                circle = Circle((col, row), 0.35, color='blue', zorder=3)
                ax.add_patch(circle)
    
    ax.set_xticks(range(9))
    ax.set_yticks(range(9))
    ax.grid(True, alpha=0.3)
    
    return ax


def plot_game_history(boards: List[np.ndarray], save_path: Optional[str] = None):
    """
    Plot a sequence of board states.
    Args:
        boards: List of board states
        save_path: Optional path to save figure
    """
    n_boards = len(boards)
    cols = min(5, n_boards)
    rows = (n_boards + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    if n_boards == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for i, board in enumerate(boards):
        render_board(board, ax=axes[i], title=f"Move {i}", show_quadrants=True)
    
    # Hide unused subplots
    for i in range(n_boards, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()

