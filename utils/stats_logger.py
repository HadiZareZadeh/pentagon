"""
Statistics logging utility for training and evaluation.
"""
import json
import os
from typing import Dict, List, Any, Optional
from datetime import datetime
import config


class StatsLogger:
    """Logger for training and evaluation statistics."""
    
    def __init__(self, log_file: Optional[str] = None):
        if log_file is None:
            log_file = os.path.join(config.LOG_DIR, 'training_stats.json')
        self.log_file = log_file
        self.stats: List[Dict[str, Any]] = []
        self._ensure_log_dir()
    
    def _ensure_log_dir(self):
        """Ensure log directory exists."""
        log_dir = os.path.dirname(self.log_file)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
    
    def log_iteration(self, iteration: int, stats: Dict[str, Any]):
        """
        Log statistics for an iteration.
        Args:
            iteration: Iteration number
            stats: Dictionary of statistics to log
        """
        entry = {
            'iteration': iteration,
            'timestamp': datetime.now().isoformat(),
            **stats
        }
        self.stats.append(entry)
        self._save()
    
    def _save(self):
        """Save stats to JSON file."""
        try:
            with open(self.log_file, 'w') as f:
                json.dump(self.stats, f, indent=2)
        except Exception as e:
            print(f"Warning: Failed to save stats: {e}")
    
    def load(self) -> List[Dict[str, Any]]:
        """Load stats from JSON file."""
        if os.path.exists(self.log_file):
            try:
                with open(self.log_file, 'r') as f:
                    self.stats = json.load(f)
                return self.stats
            except Exception as e:
                print(f"Warning: Failed to load stats: {e}")
                return []
        return []
    
    def get_stats(self) -> List[Dict[str, Any]]:
        """Get all logged statistics."""
        return self.stats

