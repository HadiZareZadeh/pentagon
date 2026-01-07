"""
Action encoding/decoding utilities for Pentago game.
"""
from typing import Tuple


def encode_action(row: int, col: int, quadrant: int, direction: int) -> int:
    """
    Encode action as single integer.
    Args:
        row: Row position (0-8)
        col: Column position (0-8)
        quadrant: Quadrant to rotate (0-8)
        direction: 0=clockwise, 1=counterclockwise
    Returns:
        Encoded action integer
    """
    return (row * 9 + col) * 18 + quadrant * 2 + direction


def decode_action(action: int) -> Tuple[int, int, int, int]:
    """
    Decode action integer to (row, col, quadrant, direction).
    Args:
        action: Encoded action integer
    Returns:
        Tuple of (row, col, quadrant, direction)
    """
    direction = action % 2
    action //= 2
    quadrant = action % 9
    action //= 9
    col = action % 9
    row = action // 9
    return row, col, quadrant, direction


def get_action_size() -> int:
    """Get total number of possible actions."""
    return 9 * 9 * 9 * 2  # 1458 actions

