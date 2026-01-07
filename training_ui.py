"""
Training UI with real-time stats display and best game visualization.
"""
import wx
import threading
from typing import Optional, Dict, Any, List
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_wxagg import FigureCanvasWxAgg
from matplotlib.figure import Figure
from training_controller import TrainingController
from utils.visualization import render_board


class TrainingFrame(wx.Frame):
    """Main frame for training control and monitoring."""
    
    def __init__(self):
        super().__init__(None, title="Pentago AlphaZero Training", size=wx.Size(1400, 900))
        
        # Training controller
        self.controller = TrainingController()
        self.controller.on_stats_update = self.on_stats_update
        self.controller.on_game_update = self.on_best_game_update
        
        # Stats tracking
        self.current_stats: Dict[str, Any] = {}
        self.stats_update_lock = threading.Lock()
        
        # Best game tracking
        self.current_best_game: Optional[Dict[str, Any]] = None
        self.game_display_index = 0
        self.game_is_playing = False
        self.game_is_paused = False
        self.game_display_speed = 1000  # milliseconds per move
        self.game_timer: Optional[wx.Timer] = None
        self.update_timer: Optional[wx.Timer] = None
        
        # Create UI
        self._create_ui()
        
        # Start stats update timer
        self._start_update_timer()
        
        # Center the window
        self.Centre()
        
        # Bind close event
        self.Bind(wx.EVT_CLOSE, self.on_close)
    
    def _create_ui(self):
        """Create the UI layout."""
        # Main panel
        main_panel = wx.Panel(self)
        main_sizer = wx.BoxSizer(wx.VERTICAL)
        
        # Title
        title_font = wx.Font(16, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD)
        title_label = wx.StaticText(main_panel, label="Pentago AlphaZero Training")
        title_label.SetFont(title_font)
        main_sizer.Add(title_label, 0, wx.ALL | wx.CENTER, 10)
        
        # Create two main sections (horizontal split)
        content_sizer = wx.BoxSizer(wx.HORIZONTAL)
        
        # Left panel: Training control and stats
        left_panel = self._create_training_panel(main_panel)
        content_sizer.Add(left_panel, 1, wx.EXPAND | wx.ALL, 5)
        
        # Right panel: Best game display
        right_panel = self._create_game_panel(main_panel)
        content_sizer.Add(right_panel, 1, wx.EXPAND | wx.ALL, 5)
        
        main_sizer.Add(content_sizer, 1, wx.EXPAND)
        main_panel.SetSizer(main_sizer)
    
    def _create_training_panel(self, parent) -> wx.Panel:
        """Create training control and stats panel."""
        # Create panel with static box
        panel = wx.Panel(parent)
        box = wx.StaticBox(panel, label="Training Control & Statistics")
        sizer = wx.StaticBoxSizer(box, wx.VERTICAL)
        
        # Control buttons
        control_panel = wx.Panel(panel)
        control_sizer = wx.BoxSizer(wx.HORIZONTAL)
        
        self.start_button = wx.Button(control_panel, label="Start Training")
        self.start_button.Bind(wx.EVT_BUTTON, self.on_start_training)
        control_sizer.Add(self.start_button, 0, wx.ALL, 5)
        
        self.stop_button = wx.Button(control_panel, label="Stop Training")
        self.stop_button.Bind(wx.EVT_BUTTON, self.on_stop_training)
        self.stop_button.Enable(False)
        control_sizer.Add(self.stop_button, 0, wx.ALL, 5)
        
        self.save_model_button = wx.Button(control_panel, label="Save Model")
        self.save_model_button.Bind(wx.EVT_BUTTON, self.on_save_model)
        control_sizer.Add(self.save_model_button, 0, wx.ALL, 5)
        
        self.load_model_button = wx.Button(control_panel, label="Load Model")
        self.load_model_button.Bind(wx.EVT_BUTTON, self.on_load_model)
        control_sizer.Add(self.load_model_button, 0, wx.ALL, 5)
        
        # Status label
        self.status_label = wx.StaticText(control_panel, label="Status: Idle")
        control_sizer.Add(self.status_label, 0, wx.ALL | wx.ALIGN_CENTER_VERTICAL, 5)
        control_sizer.AddStretchSpacer()
        
        control_panel.SetSizer(control_sizer)
        sizer.Add(control_panel, 0, wx.EXPAND | wx.ALL, 5)
        
        # Stats display (scrolled text)
        self.stats_text = wx.TextCtrl(
            panel,
            style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_WORDWRAP,
            value=""
        )
        font = wx.Font(9, wx.FONTFAMILY_TELETYPE, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_NORMAL)
        self.stats_text.SetFont(font)
        sizer.Add(self.stats_text, 1, wx.EXPAND | wx.ALL, 5)
        
        panel.SetSizer(sizer)
        
        # Initialize stats display
        self._update_stats_display()
        
        return panel
    
    def _create_game_panel(self, parent) -> wx.Panel:
        """Create best game display panel."""
        # Create panel with static box
        panel = wx.Panel(parent)
        box = wx.StaticBox(panel, label="Best Game Display")
        sizer = wx.StaticBoxSizer(box, wx.VERTICAL)
        
        # Control buttons
        control_panel = wx.Panel(panel)
        control_sizer = wx.BoxSizer(wx.HORIZONTAL)
        
        self.game_start_button = wx.Button(control_panel, label="Start")
        self.game_start_button.Bind(wx.EVT_BUTTON, self.on_start_game_display)
        control_sizer.Add(self.game_start_button, 0, wx.ALL, 5)
        
        self.game_pause_button = wx.Button(control_panel, label="Pause")
        self.game_pause_button.Bind(wx.EVT_BUTTON, self.on_pause_game_display)
        self.game_pause_button.Enable(False)
        control_sizer.Add(self.game_pause_button, 0, wx.ALL, 5)
        
        self.game_restart_button = wx.Button(control_panel, label="Restart")
        self.game_restart_button.Bind(wx.EVT_BUTTON, self.on_restart_game_display)
        control_sizer.Add(self.game_restart_button, 0, wx.ALL, 5)
        
        self.game_reload_button = wx.Button(control_panel, label="Reload")
        self.game_reload_button.Bind(wx.EVT_BUTTON, self.on_reload_game_display)
        control_sizer.Add(self.game_reload_button, 0, wx.ALL, 5)
        
        self.game_prev_button = wx.Button(control_panel, label="Previous Step")
        self.game_prev_button.Bind(wx.EVT_BUTTON, self.on_previous_step)
        control_sizer.Add(self.game_prev_button, 0, wx.ALL, 5)
        
        self.game_next_button = wx.Button(control_panel, label="Next Step")
        self.game_next_button.Bind(wx.EVT_BUTTON, self.on_next_step)
        control_sizer.Add(self.game_next_button, 0, wx.ALL, 5)
        
        # Game info label
        self.game_info_label = wx.StaticText(control_panel, label="No game available")
        control_sizer.Add(self.game_info_label, 0, wx.ALL | wx.ALIGN_CENTER_VERTICAL, 5)
        control_sizer.AddStretchSpacer()
        
        control_panel.SetSizer(control_sizer)
        sizer.Add(control_panel, 0, wx.EXPAND | wx.ALL, 5)
        
        # Game display area (matplotlib)
        self.game_fig = Figure(figsize=(6, 6), dpi=100)
        self.game_ax = self.game_fig.add_subplot(111)
        self.game_canvas = FigureCanvasWxAgg(panel, -1, self.game_fig)
        sizer.Add(self.game_canvas, 1, wx.EXPAND | wx.ALL, 5)
        
        # Initialize with empty board
        empty_board = np.zeros((9, 9), dtype=np.int32)
        render_board(empty_board, ax=self.game_ax, title="No game loaded")
        self.game_canvas.draw()
        
        panel.SetSizer(sizer)
        return panel
    
    def on_start_training(self, event):
        """Start training."""
        # Always start from iteration 0, even if a model was loaded
        # (the model weights are still used, but iteration counter starts fresh)
        start_iteration = 0
        
        if self.controller.start_training(start_iteration):
            self.start_button.Enable(False)
            self.stop_button.Enable(True)
            self.save_model_button.Enable(False)
            self.load_model_button.Enable(False)
            self.status_label.SetLabel("Status: Starting...")
    
    def on_stop_training(self, event):
        """Stop training."""
        self.controller.stop_training()
        # Keep start button disabled while stopping
        self.start_button.Enable(False)
        self.stop_button.Enable(False)
        self.status_label.SetLabel("Status: Stopping...")
    
    def on_save_model(self, event):
        """Save the current model to a file."""
        # Wait for training to stop if it's currently stopping
        if self.controller.is_training:
            wx.MessageBox("Please stop training before saving the model.", "Training Active", 
                         wx.OK | wx.ICON_WARNING)
            return
        
        # Create file dialog (default to checkpoints directory if it exists)
        import os
        import config as cfg
        default_dir = cfg.CHECKPOINT_DIR if os.path.exists(cfg.CHECKPOINT_DIR) else ""
        
        with wx.FileDialog(
            self,
            "Save Model",
            defaultDir=default_dir,
            defaultFile="best_model.pth",
            wildcard="PyTorch model files (*.pth)|*.pth|All files (*.*)|*.*",
            style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT
        ) as fileDialog:
            if fileDialog.ShowModal() == wx.ID_CANCEL:
                return
            
            filepath = fileDialog.GetPath()
            
            # Save the model
            try:
                actual_filepath = self.controller.save_model(filepath)
                wx.MessageBox(f"Model saved successfully to:\n{actual_filepath}", "Save Successful", 
                             wx.OK | wx.ICON_INFORMATION)
            except Exception as e:
                wx.MessageBox(f"Failed to save model:\n{str(e)}", "Save Failed", wx.OK | wx.ICON_ERROR)
    
    def on_load_model(self, event):
        """Load a model from a file and prepare for resuming training."""
        # Check if training is active
        if self.controller.is_training:
            wx.MessageBox("Please stop training before loading a model.", "Training Active", 
                         wx.OK | wx.ICON_WARNING)
            return
        
        # Create file dialog (default to checkpoints directory if it exists)
        import os
        import config as cfg
        default_dir = cfg.CHECKPOINT_DIR if os.path.exists(cfg.CHECKPOINT_DIR) else ""
        
        with wx.FileDialog(
            self,
            "Load Model",
            defaultDir=default_dir,
            wildcard="PyTorch model files (*.pth)|*.pth|All files (*.*)|*.*",
            style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST
        ) as fileDialog:
            if fileDialog.ShowModal() == wx.ID_CANCEL:
                return
            
            filepath = fileDialog.GetPath()
            
            # Load the model
            checkpoint_info = self.controller.load_model(filepath)
            if checkpoint_info:
                iteration = checkpoint_info.get('iteration', 0)
                best_wr = checkpoint_info.get('best_win_rate', 0.0)
                config_mismatch = checkpoint_info.get('config_mismatch')
                
                # Check for config mismatch
                if config_mismatch:
                    warning_msg = "WARNING: Configuration mismatch detected!\n\n"
                    warning_msg += "The loaded model was trained with different configuration:\n\n"
                    for mismatch in config_mismatch:
                        warning_msg += f"  • {mismatch}\n"
                    warning_msg += "\nLoading this model may cause errors or incorrect behavior.\n"
                    warning_msg += "Make sure your current config matches the saved model's config."
                    
                    dlg = wx.MessageDialog(
                        self,
                        warning_msg,
                        "Configuration Mismatch",
                        wx.OK | wx.CANCEL | wx.ICON_WARNING
                    )
                    result = dlg.ShowModal()
                    dlg.Destroy()
                    
                    if result == wx.ID_CANCEL:
                        # User cancelled, don't proceed
                        return
                
                # Show success message
                msg = f"Model loaded successfully!\n"
                if iteration is not None:
                    msg += f"Iteration: {iteration}\n"
                if best_wr is not None:
                    msg += f"Best Win Rate: {best_wr:.2%}"
                
                wx.MessageBox(msg, "Load Successful", wx.OK | wx.ICON_INFORMATION)
                
                # Update status to show loaded iteration
                if iteration is not None:
                    self.status_label.SetLabel(f"Status: Model loaded (Iteration {iteration})")
            else:
                wx.MessageBox("Failed to load model. Please check that the file is a valid checkpoint.", 
                             "Load Failed", wx.OK | wx.ICON_ERROR)
    
    def on_stats_update(self, stats: Dict[str, Any]):
        """Callback for stats updates from controller."""
        with self.stats_update_lock:
            self.current_stats = stats
    
    def on_best_game_update(self, game: Dict[str, Any]):
        """Callback when best game is updated."""
        wx.CallAfter(self._update_best_game_ui, game)
    
    def _update_best_game_ui(self, game: Dict[str, Any]):
        """Update best game UI (must be called on main thread)."""
        self.current_best_game = game
        if not self.game_is_playing:
            # Update info label
            iteration = game.get('iteration', 0)
            length = game.get('length', 0)
            outcome = game.get('outcome', 0)
            outcome_str = "Win" if outcome > 0 else ("Draw" if outcome == 0 else "Loss")
            self.game_info_label.SetLabel(
                f"Iteration: {iteration}, Length: {length}, Outcome: {outcome_str}"
            )
            # Reset display index and update navigation buttons
            self.game_display_index = 0
            self._update_navigation_buttons()
    
    def _start_update_timer(self):
        """Start the UI update timer."""
        self.update_timer = wx.Timer(self)
        self.Bind(wx.EVT_TIMER, self.on_update_timer, self.update_timer)
        self.update_timer.Start(100)  # Update every 100ms
    
    def on_update_timer(self, event):
        """Handle update timer event."""
        self._update_ui()
    
    def _update_ui(self):
        """Update UI elements."""
        # Update stats display
        self._update_stats_display()
        
        # Update status
        status = self.controller.get_current_status()
        phase = status.get('phase', 'Training')
        
        if status['is_training']:
            iteration = status.get('iteration', 0)
            self.status_label.SetLabel(f"Status: {phase} (Iteration {iteration})")
            # Disable start button while training or stopping
            self.start_button.Enable(False)
            # Disable save/load buttons while training
            self.save_model_button.Enable(False)
            self.load_model_button.Enable(False)
        else:
            self.status_label.SetLabel("Status: Idle")
            self.start_button.Enable(True)
            self.stop_button.Enable(False)
            # Enable save/load buttons when not training
            self.save_model_button.Enable(True)
            self.load_model_button.Enable(True)
    
    def _update_stats_display(self):
        """Update the stats text display."""
        with self.stats_update_lock:
            stats = self.current_stats.copy()
        
        if not stats:
            text = "No statistics available yet.\nClick 'Start Training' to begin.\n"
        else:
            # Format stats
            lines = []
            lines.append("=" * 50)
            lines.append("TRAINING STATISTICS")
            lines.append("=" * 50)
            lines.append("")
            
            iteration = stats.get('iteration', 0)
            phase = stats.get('phase', 'Unknown')
            lines.append(f"Iteration: {iteration}")
            lines.append(f"Phase: {phase}")
            lines.append("")
            
            lines.append("-" * 50)
            lines.append("Self-Play Statistics:")
            lines.append("-" * 50)
            if 'games_completed' in stats:
                lines.append(f"Games Completed: {stats.get('games_completed', 0)} / {stats.get('total_games', 0)}")
            lines.append(f"Wins: {stats.get('self_play_wins', 0)}")
            lines.append(f"Losses: {stats.get('self_play_losses', 0)}")
            lines.append(f"Draws: {stats.get('self_play_draws', 0)}")
            lines.append(f"Average Game Length: {stats.get('avg_game_length', 0):.2f} moves")
            lines.append("")
            
            lines.append("-" * 50)
            lines.append("Buffer & Training:")
            lines.append("-" * 50)
            lines.append(f"Buffer Size: {stats.get('buffer_size', 0)}")
            if 'policy_loss' in stats:
                lines.append(f"Policy Loss: {stats.get('policy_loss', 0):.6f}")
                lines.append(f"Value Loss: {stats.get('value_loss', 0):.6f}")
                lines.append(f"Total Loss: {stats.get('total_loss', 0):.6f}")
            lines.append("")
            
            if 'eval_win_rate' in stats:
                lines.append("-" * 50)
                lines.append("Evaluation:")
                lines.append("-" * 50)
                lines.append(f"Win Rate: {stats.get('eval_win_rate', 0):.2%}")
                lines.append(f"Wins: {stats.get('eval_wins', 0)}")
                lines.append(f"Losses: {stats.get('eval_losses', 0)}")
                lines.append(f"Avg Game Length: {stats.get('eval_avg_game_length', 0):.2f} moves")
                lines.append("")
            
            lines.append("-" * 50)
            lines.append("Best Performance:")
            lines.append("-" * 50)
            best_wr = stats.get('best_win_rate', 0)
            lines.append(f"Best Win Rate: {best_wr:.2%}")
            lines.append("")
            
            if 'error' in stats:
                lines.append("-" * 50)
                lines.append("ERROR:")
                lines.append("-" * 50)
                lines.append(f"{stats.get('error_type', 'Error')}: {stats.get('error', 'Unknown error')}")
            
            text = "\n".join(lines)
        
        self.stats_text.SetValue(text)
        # Auto-scroll to bottom
        self.stats_text.SetInsertionPointEnd()
    
    def on_start_game_display(self, event):
        """Start displaying the best game."""
        if self.current_best_game is None:
            # Try to get best game from controller
            best_game = self.controller.get_best_game()
            if best_game is None:
                return
            self.current_best_game = best_game
        
        if self.game_is_playing:
            return
        
        self.game_is_playing = True
        self.game_is_paused = False
        self.game_display_index = 0
        self.game_start_button.Enable(False)
        self.game_pause_button.Enable(True)
        self.game_restart_button.Enable(True)
        self._update_navigation_buttons()
        
        # Start game timer
        self._start_game_timer()
    
    def on_pause_game_display(self, event):
        """Pause/resume game display."""
        if not self.game_is_playing:
            return
        
        self.game_is_paused = not self.game_is_paused
        if self.game_is_paused:
            self.game_pause_button.SetLabel("Resume")
            self._stop_game_timer()
        else:
            self.game_pause_button.SetLabel("Pause")
            self._start_game_timer()
    
    def on_restart_game_display(self, event):
        """Restart game display from beginning."""
        if self.current_best_game is None:
            return
        
        self.game_display_index = 0
        self.game_is_paused = False
        self.game_pause_button.SetLabel("Pause")
        
        # If playing, just reset and continue
        if self.game_is_playing:
            self._update_game_board()
            self._update_navigation_buttons()
        else:
            # If not playing, start playing
            self.on_start_game_display(event)
    
    def on_reload_game_display(self, event):
        """Reload and start displaying the new best game."""
        # Get latest best game
        best_game = self.controller.get_best_game()
        if best_game is None:
            return
        
        # Stop current display
        was_playing = self.game_is_playing
        self.game_is_playing = False
        self.game_is_paused = False
        self._stop_game_timer()
        
        # Update to new game
        self.current_best_game = best_game
        self.game_display_index = 0
        
        # Update info
        iteration = best_game.get('iteration', 0)
        length = best_game.get('length', 0)
        outcome = best_game.get('outcome', 0)
        outcome_str = "Win" if outcome > 0 else ("Draw" if outcome == 0 else "Loss")
        self.game_info_label.SetLabel(
            f"Iteration: {iteration}, Length: {length}, Outcome: {outcome_str}"
        )
        
        # Update button states
        self._update_navigation_buttons()
        
        # Restart if was playing
        if was_playing:
            self.on_start_game_display(event)
        else:
            self._update_game_board()
    
    def on_previous_step(self, event):
        """Move to previous step in the game."""
        if self.current_best_game is None:
            return
        
        game_history = self.current_best_game.get('game_history', [])
        if not game_history:
            return
        
        # Stop automatic playback if running
        if self.game_is_playing:
            self.game_is_playing = False
            self.game_start_button.Enable(True)
            self.game_pause_button.Enable(False)
            self.game_pause_button.SetLabel("Pause")
            self._stop_game_timer()
        
        # Move to previous step
        if self.game_display_index > 0:
            self.game_display_index -= 1
            self._update_game_board()
            self._update_navigation_buttons()
    
    def on_next_step(self, event):
        """Move to next step in the game."""
        if self.current_best_game is None:
            return
        
        game_history = self.current_best_game.get('game_history', [])
        if not game_history:
            return
        
        # Stop automatic playback if running
        if self.game_is_playing:
            self.game_is_playing = False
            self.game_start_button.Enable(True)
            self.game_pause_button.Enable(False)
            self.game_pause_button.SetLabel("Pause")
            self._stop_game_timer()
        
        # Move to next step
        if self.game_display_index < len(game_history) - 1:
            self.game_display_index += 1
            self._update_game_board()
            self._update_navigation_buttons()
    
    def _update_navigation_buttons(self):
        """Update the state of navigation buttons based on current position."""
        if self.current_best_game is None:
            self.game_prev_button.Enable(False)
            self.game_next_button.Enable(False)
            return
        
        game_history = self.current_best_game.get('game_history', [])
        if not game_history:
            self.game_prev_button.Enable(False)
            self.game_next_button.Enable(False)
            return
        
        # Enable/disable previous button
        self.game_prev_button.Enable(self.game_display_index > 0)
        
        # Enable/disable next button
        self.game_next_button.Enable(self.game_display_index < len(game_history) - 1)
    
    def _start_game_timer(self):
        """Start the game display timer."""
        if self.game_timer:
            self.game_timer.Stop()
        self.game_timer = wx.Timer(self)
        self.Bind(wx.EVT_TIMER, self.on_game_timer, self.game_timer)
        self.game_timer.Start(self.game_display_speed, oneShot=False)
    
    def _stop_game_timer(self):
        """Stop the game display timer."""
        if self.game_timer:
            self.game_timer.Stop()
            self.game_timer = None
    
    def on_game_timer(self, event):
        """Handle game display timer event."""
        if not self.game_is_playing or self.game_is_paused:
            return
        
        # Update board first (shows current state)
        self._update_game_board()
        
        # Then advance index
        if self.current_best_game:
            game_history = self.current_best_game.get('game_history', [])
            if game_history:
                self.game_display_index += 1
                # Stop at the end (keep showing last state)
                if self.game_display_index >= len(game_history):
                    self.game_display_index = len(game_history) - 1
                    # Stop automatic playback when reaching the end
                    self.game_is_playing = False
                    self.game_start_button.Enable(True)
                    self.game_pause_button.Enable(False)
                    self.game_pause_button.SetLabel("Pause")
                    self._stop_game_timer()
                    self._update_navigation_buttons()
    
    def _update_game_board(self):
        """Update the game board display."""
        if self.current_best_game is None:
            return
        
        game_history = self.current_best_game.get('game_history', [])
        if not game_history:
            return
        
        # Get current state (ensure index is valid)
        index = min(self.game_display_index, len(game_history) - 1)
        state, _ = game_history[index]
        
        # Update board
        self.game_ax.clear()
        iteration = self.current_best_game.get('iteration', 0)
        outcome = self.current_best_game.get('outcome', 0)
        outcome_str = "Win" if outcome > 0 else ("Draw" if outcome == 0 else "Loss")
        title = f"Best Game (Iter {iteration}, {outcome_str}) - Move {index + 1}/{len(game_history)}"
        render_board(state, ax=self.game_ax, title=title)
        
        # Redraw
        self.game_canvas.draw()
    
    def on_close(self, event):
        """Handle window close event."""
        # Stop timers
        if self.game_timer:
            self.game_timer.Stop()
        if self.update_timer:
            self.update_timer.Stop()
        
        # Stop training if running
        if self.controller.is_training:
            self.controller.stop_training()
        
        # Destroy window
        self.Destroy()


class TrainingApp(wx.App):
    """Application class."""
    
    def OnInit(self):
        frame = TrainingFrame()
        frame.Show()
        return True


def main():
    """Main entry point."""
    app = TrainingApp()
    app.MainLoop()


if __name__ == "__main__":
    main()
