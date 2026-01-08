"""
Interactive Pentago game: User vs AI Agent.
Allows user to play against a trained model with a graphical board interface.
"""
import wx
import threading
import time
import numpy as np
import torch
from typing import Optional, Tuple
from pathlib import Path
from game.pentago import PentagoGame
from model.pentago_net import PentagoNet
from rl.mcts import MCTS
import config
from utils.visualization import render_board
from utils.action_utils import decode_action
from matplotlib.backends.backend_wxagg import FigureCanvasWxAgg
from matplotlib.figure import Figure


class PentagoBoardPanel(wx.Panel):
    """Interactive board panel for Pentago game."""
    
    def __init__(self, parent, game: PentagoGame, on_action):
        super().__init__(parent)
        self.game = game
        self.on_action = on_action
        
        # Game state
        self.selected_position: Optional[Tuple[int, int]] = None
        self.waiting_for_rotation = False
        
        # Create matplotlib figure and canvas
        self.figure = Figure(figsize=(8, 8), dpi=100)
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasWxAgg(self, -1, self.figure)
        
        # Bind click events
        self.canvas.mpl_connect('button_press_event', self.on_board_click)
        
        # Rotation buttons (will be created when needed)
        self.rotation_buttons = {}
        self.rotation_panel = None
        
        # Layout
        main_sizer = wx.BoxSizer(wx.VERTICAL)
        main_sizer.Add(self.canvas, 1, wx.EXPAND | wx.ALL, 5)
        
        # Rotation buttons panel (initially hidden)
        self.rotation_panel = self._create_rotation_panel()
        main_sizer.Add(self.rotation_panel, 0, wx.EXPAND | wx.ALL, 5)
        self.rotation_panel.Hide()
        
        # Status label
        self.status_label = wx.StaticText(self, label="Click a cell to place your piece")
        main_sizer.Add(self.status_label, 0, wx.ALL | wx.CENTER, 5)
        
        self.SetSizer(main_sizer)
        
        # Update board
        self.update_board()
    
    def on_board_click(self, event):
        """Handle board click events."""
        if not event.inaxes or self.game.game_over:
            return
        
        # Handle right-click (cancel selection)
        if event.button == 3:  # Right mouse button
            if self.waiting_for_rotation and self.selected_position is not None:
                # Cancel selection
                self.selected_position = None
                self.waiting_for_rotation = False
                self._hide_rotation_buttons()
                self.update_board()
                self.status_label.SetLabel("Click an empty cell to place your piece")
            return
        
        # Only handle left mouse button for moves
        if event.button != 1:
            return
        
        # Convert click coordinates to board coordinates
        col = int(round(event.xdata))
        row = int(round(event.ydata))
        
        # Validate coordinates
        if row < 0 or row >= 9 or col < 0 or col >= 9:
            return
        
        # Check if it's player's turn (player 1 is always human)
        if self.game.current_player != 1:
            return
        
        # Only handle piece placement, rotation is handled by buttons
        if not self.waiting_for_rotation:
            # First phase: select position to place piece
            if self.game.board[row, col] == 0:
                self.selected_position = (row, col)
                self.waiting_for_rotation = True
                self._show_rotation_buttons()
                self.update_board()
                self.status_label.SetLabel(
                    f"Position ({row}, {col}) selected. Select rotation for a quadrant."
                )
    
    def _create_rotation_panel(self) -> wx.Panel:
        """Create panel with rotation buttons for each quadrant."""
        panel = wx.Panel(self)
        box = wx.StaticBox(panel, label="Select Quadrant Rotation")
        sizer = wx.StaticBoxSizer(box, wx.VERTICAL)
        
        # Create grid for 9 quadrants (3x3)
        grid_sizer = wx.GridSizer(rows=3, cols=3, hgap=5, vgap=5)
        
        # Quadrant labels mapping: 0-8 in row-major order
        quadrant_labels = [
            "Q0", "Q1", "Q2",
            "Q3", "Q4", "Q5",
            "Q6", "Q7", "Q8"
        ]
        
        # Create buttons for each quadrant
        for quadrant in range(9):
            quadrant_panel = wx.Panel(panel)
            quadrant_sizer = wx.BoxSizer(wx.VERTICAL)
            
            # Quadrant label
            label = wx.StaticText(quadrant_panel, label=quadrant_labels[quadrant])
            label.SetFont(wx.Font(9, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD))
            quadrant_sizer.Add(label, 0, wx.ALL | wx.CENTER, 2)
            
            # Button sizer for clockwise and counter-clockwise
            button_sizer = wx.BoxSizer(wx.HORIZONTAL)
            
            # Clockwise button (↻)
            cw_button = wx.Button(quadrant_panel, label="↻", size=wx.Size(40, 40))
            cw_button.SetToolTip(f"Quadrant {quadrant}: Rotate clockwise")
            cw_button.SetFont(wx.Font(16, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_NORMAL))
            cw_button.Bind(wx.EVT_BUTTON, lambda e, q=quadrant, d=0: self._on_rotation_button(q, d))
            button_sizer.Add(cw_button, 1, wx.EXPAND | wx.ALL, 2)
            
            # Counter-clockwise button (↺)
            ccw_button = wx.Button(quadrant_panel, label="↺", size=wx.Size(40, 40))
            ccw_button.SetToolTip(f"Quadrant {quadrant}: Rotate counter-clockwise")
            ccw_button.SetFont(wx.Font(16, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_NORMAL))
            ccw_button.Bind(wx.EVT_BUTTON, lambda e, q=quadrant, d=1: self._on_rotation_button(q, d))
            button_sizer.Add(ccw_button, 1, wx.EXPAND | wx.ALL, 2)
            
            quadrant_sizer.Add(button_sizer, 0, wx.EXPAND)
            quadrant_panel.SetSizer(quadrant_sizer)
            
            grid_sizer.Add(quadrant_panel, 0, wx.EXPAND | wx.ALL, 5)
            self.rotation_buttons[quadrant] = (cw_button, ccw_button)
        
        sizer.Add(grid_sizer, 0, wx.ALL | wx.CENTER, 5)
        panel.SetSizer(sizer)
        
        return panel
    
    def _show_rotation_buttons(self):
        """Show rotation buttons."""
        if self.rotation_panel:
            self.rotation_panel.Show(True)
            self.Layout()
            self.GetParent().Layout() if self.GetParent() else None
    
    def _hide_rotation_buttons(self):
        """Hide rotation buttons."""
        if self.rotation_panel:
            self.rotation_panel.Show(False)
            self.Layout()
            self.GetParent().Layout() if self.GetParent() else None
    
    def _on_rotation_button(self, quadrant: int, direction: int):
        """Handle rotation button click."""
        if self.selected_position is None:
            return
        
        row, col = self.selected_position
        
        # Create action
        action = self.game._encode_action(row, col, quadrant, direction)
        
        # Reset state
        self.selected_position = None
        self.waiting_for_rotation = False
        self._hide_rotation_buttons()
        
        # Callback with action
        self.on_action(action)
    
    def update_board(self):
        """Update the board display."""
        self.ax.clear()
        
        # Get current state
        state = self.game.get_state()
        
        # Create title
        if self.game.game_over:
            if self.game.winner == 1:
                title = "Game Over - You Win!"
            elif self.game.winner == 2:
                title = "Game Over - AI Wins!"
            else:
                title = "Game Over - Draw!"
        elif self.game.current_player == 1:
            if self.waiting_for_rotation and self.selected_position:
                title = f"Your turn - Select rotation (Selected: {self.selected_position})"
            else:
                title = "Your turn - Click to place a piece"
        else:
            title = "AI's turn - Thinking..."
        
        # Render board
        render_board(state, ax=self.ax, title=title)
        
        # Highlight selected position
        if self.selected_position:
            row, col = self.selected_position
            from matplotlib.patches import Rectangle
            highlight = Rectangle((col - 0.4, row - 0.4), 0.8, 0.8, 
                                fill=False, edgecolor='yellow', linewidth=3, zorder=4)
            self.ax.add_patch(highlight)
        
        # Redraw
        self.canvas.draw()
        
        # Update status
        if not self.game.game_over:
            if self.game.current_player == 1:
                if self.waiting_for_rotation:
                    if self.selected_position:
                        self.status_label.SetLabel(
                            f"Selected: {self.selected_position}. Click a rotation button below."
                        )
                else:
                    self.status_label.SetLabel("Click an empty cell to place your piece")
            else:
                self.status_label.SetLabel("AI is thinking...")
        else:
            if self.game.winner == 1:
                self.status_label.SetLabel("Congratulations! You won!")
            elif self.game.winner == 2:
                self.status_label.SetLabel("AI won. Better luck next time!")
            else:
                self.status_label.SetLabel("It's a draw!")


class PlayFrame(wx.Frame):
    """Main frame for playing against AI."""
    
    def __init__(self):
        super().__init__(None, title="Pentago - Play Against AI", size=wx.Size(1000, 800))
        
        # Initialize game
        self.game = PentagoGame()
        
        # AI components
        self.model: Optional[PentagoNet] = None
        self.mcts: Optional[MCTS] = None
        self.model_path: Optional[str] = None
        self.ai_thinking = False
        
        # AI thinking time tracking
        self.ai_total_time = 0.0  # Total accumulated thinking time
        self.ai_turn_start_time: Optional[float] = None  # Start time of current turn
        self.ai_thinking_timer: Optional[wx.Timer] = None
        
        # Create UI
        self._create_ui()
        
        # Start timer for updating AI thinking time display
        self._start_thinking_timer()
        
        # Center window
        self.Centre()
        
        # Bind close event
        self.Bind(wx.EVT_CLOSE, self.on_close)
    
    def _create_ui(self):
        """Create the UI layout."""
        main_panel = wx.Panel(self)
        main_sizer = wx.BoxSizer(wx.VERTICAL)
        
        # Title
        title_font = wx.Font(16, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD)
        title_label = wx.StaticText(main_panel, label="Pentago - Play Against AI")
        title_label.SetFont(title_font)
        main_sizer.Add(title_label, 0, wx.ALL | wx.CENTER, 10)
        
        # Model selection panel
        model_panel = self._create_model_panel(main_panel)
        main_sizer.Add(model_panel, 0, wx.EXPAND | wx.ALL, 5)
        
        # Board and controls panel
        content_panel = wx.Panel(main_panel)
        content_sizer = wx.BoxSizer(wx.HORIZONTAL)
        
        # Board panel
        self.board_panel = PentagoBoardPanel(content_panel, self.game, self.on_user_action)
        content_sizer.Add(self.board_panel, 1, wx.EXPAND | wx.ALL, 5)
        
        # Control panel
        control_panel = self._create_control_panel(content_panel)
        content_sizer.Add(control_panel, 0, wx.EXPAND | wx.ALL, 5)
        
        content_panel.SetSizer(content_sizer)
        main_sizer.Add(content_panel, 1, wx.EXPAND)
        
        main_panel.SetSizer(main_sizer)
    
    def _create_model_panel(self, parent) -> wx.Panel:
        """Create model selection panel."""
        panel = wx.Panel(parent)
        box = wx.StaticBox(panel, label="Model Selection")
        sizer = wx.StaticBoxSizer(box, wx.HORIZONTAL)
        
        # Model file path
        sizer.Add(wx.StaticText(panel, label="Model File:"), 0, wx.ALL | wx.ALIGN_CENTER_VERTICAL, 5)
        
        self.model_file_text = wx.TextCtrl(panel, style=wx.TE_READONLY)
        self.model_file_text.SetMinSize(wx.Size(300, -1))
        sizer.Add(self.model_file_text, 1, wx.ALL | wx.EXPAND, 5)
        
        # Browse button
        browse_button = wx.Button(panel, label="Browse...")
        browse_button.Bind(wx.EVT_BUTTON, self.on_browse_model)
        sizer.Add(browse_button, 0, wx.ALL, 5)
        
        # Load button
        self.load_button = wx.Button(panel, label="Load Model")
        self.load_button.Bind(wx.EVT_BUTTON, self.on_load_model)
        self.load_button.Enable(False)
        sizer.Add(self.load_button, 0, wx.ALL, 5)
        
        # Status indicator
        self.model_status_label = wx.StaticText(panel, label="No model loaded")
        self.model_status_label.SetForegroundColour(wx.Colour(128, 128, 128))
        sizer.Add(self.model_status_label, 0, wx.ALL | wx.ALIGN_CENTER_VERTICAL, 5)
        
        panel.SetSizer(sizer)
        return panel
    
    def _create_control_panel(self, parent) -> wx.Panel:
        """Create control panel."""
        panel = wx.Panel(parent)
        box = wx.StaticBox(panel, label="Game Controls")
        sizer = wx.StaticBoxSizer(box, wx.VERTICAL)
        
        # New game button
        new_game_button = wx.Button(panel, label="New Game")
        new_game_button.Bind(wx.EVT_BUTTON, self.on_new_game)
        sizer.Add(new_game_button, 0, wx.ALL | wx.EXPAND, 5)
        
        # Cancel selection button
        cancel_button = wx.Button(panel, label="Cancel Selection")
        cancel_button.Bind(wx.EVT_BUTTON, self.on_cancel_selection)
        sizer.Add(cancel_button, 0, wx.ALL | wx.EXPAND, 5)
        
        # Game info
        info_panel = wx.Panel(panel)
        info_sizer = wx.BoxSizer(wx.VERTICAL)
        
        self.game_info_label = wx.StaticText(info_panel, label="Game Status:\nNot started")
        info_sizer.Add(self.game_info_label, 0, wx.ALL, 5)
        
        self.current_player_label = wx.StaticText(info_panel, label="Current Player: -")
        info_sizer.Add(self.current_player_label, 0, wx.ALL, 5)
        
        self.move_count_label = wx.StaticText(info_panel, label="Moves: 0")
        info_sizer.Add(self.move_count_label, 0, wx.ALL, 5)
        
        # AI thinking time labels
        info_sizer.Add(wx.StaticLine(info_panel), 0, wx.EXPAND | wx.ALL, 5)
        
        ai_time_label = wx.StaticText(info_panel, label="AI Thinking Time:")
        ai_time_label.SetFont(wx.Font(10, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD))
        info_sizer.Add(ai_time_label, 0, wx.ALL, 5)
        
        self.ai_current_turn_label = wx.StaticText(info_panel, label="Current Turn: 0.0s")
        self.ai_current_turn_label.SetForegroundColour(wx.Colour(0, 128, 255))
        info_sizer.Add(self.ai_current_turn_label, 0, wx.ALL, 3)
        
        self.ai_total_time_label = wx.StaticText(info_panel, label="Total Time: 0.0s")
        self.ai_total_time_label.SetForegroundColour(wx.Colour(128, 0, 128))
        info_sizer.Add(self.ai_total_time_label, 0, wx.ALL, 3)
        
        info_panel.SetSizer(info_sizer)
        sizer.Add(info_panel, 0, wx.ALL | wx.EXPAND, 5)
        
        # Instructions
        instructions = wx.StaticText(
            panel,
            label="How to Play:\n\n"
                  "1. Click an empty cell to place your piece\n"
                  "2. Click on any cell in a quadrant to rotate it\n"
                  "3. Right-click or use Cancel to deselect\n"
                  "4. Get 5 in a row to win!\n\n"
                  "Quadrants:\n"
                  "0 1 2\n"
                  "3 4 5\n"
                  "6 7 8"
        )
        instructions.SetFont(wx.Font(9, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_NORMAL))
        sizer.Add(instructions, 1, wx.ALL | wx.EXPAND, 5)
        
        panel.SetSizer(sizer)
        return panel
    
    def on_browse_model(self, event):
        """Browse for model file."""
        import os
        default_dir = config.CHECKPOINT_DIR if os.path.exists(config.CHECKPOINT_DIR) else ""
        
        with wx.FileDialog(
            self,
            "Select Model File",
            defaultDir=default_dir,
            wildcard="PyTorch model files (*.pth)|*.pth|All files (*.*)|*.*",
            style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST
        ) as fileDialog:
            if fileDialog.ShowModal() == wx.ID_CANCEL:
                return
            
            filepath = fileDialog.GetPath()
            self.model_file_text.SetValue(filepath)
            self.model_path = filepath
            self.load_button.Enable(True)
    
    def on_load_model(self, event):
        """Load the selected model."""
        if not self.model_path:
            wx.MessageBox("Please select a model file first.", "No Model Selected", 
                         wx.OK | wx.ICON_WARNING)
            return
        
        try:
            # Create model
            self.model = PentagoNet(
                board_size=config.BOARD_SIZE,
                action_size=config.ACTION_SIZE,
                num_res_blocks=config.NUM_RES_BLOCKS,
                num_filters=config.NUM_FILTERS,
                value_head_size=config.VALUE_HEAD_SIZE
            ).to(config.DEVICE)
            
            # Load checkpoint
            checkpoint = torch.load(self.model_path, map_location=config.DEVICE)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            
            # Create MCTS
            self.mcts = MCTS(
                game=self.game,
                model=self.model,
                num_simulations=config.NUM_SIMULATIONS,
                c_puct=config.C_PUCT,
                dirichlet_alpha=config.DIRICHLET_ALPHA,
                dirichlet_epsilon=config.DIRICHLET_EPSILON,
                device=config.DEVICE
            )
            
            # Update UI
            self.model_status_label.SetLabel("Model loaded successfully")
            self.model_status_label.SetForegroundColour(wx.Colour(0, 128, 0))
            
            # Enable new game
            self.on_new_game(event)
            
            wx.MessageBox("Model loaded successfully! You can now start a new game.", 
                         "Model Loaded", wx.OK | wx.ICON_INFORMATION)
        
        except Exception as e:
            wx.MessageBox(f"Failed to load model:\n{str(e)}", "Load Error", 
                         wx.OK | wx.ICON_ERROR)
            self.model_status_label.SetLabel("Load failed")
            self.model_status_label.SetForegroundColour(wx.Colour(255, 0, 0))
    
    def on_new_game(self, event):
        """Start a new game."""
        if self.model is None:
            wx.MessageBox("Please load a model first.", "No Model Loaded", 
                         wx.OK | wx.ICON_WARNING)
            return
        
        # Reset game
        self.game.reset()
        self.ai_thinking = False
        
        # Reset AI thinking time
        self.ai_total_time = 0.0
        self.ai_turn_start_time = None
        self._update_ai_time_labels()
        
        # Reset board panel state
        self.board_panel.selected_position = None
        self.board_panel.waiting_for_rotation = False
        self.board_panel._hide_rotation_buttons()
        
        # Update UI
        self.board_panel.update_board()
        self._update_game_info()
        
        # Randomly decide who goes first (optional: user always goes first)
        # For now, player 1 (user) always goes first
        if self.game.current_player == 2:
            # AI goes first
            wx.CallAfter(self.make_ai_move)
    
    def on_cancel_selection(self, event):
        """Cancel the current selection."""
        if self.board_panel.waiting_for_rotation:
            self.board_panel.selected_position = None
            self.board_panel.waiting_for_rotation = False
            self.board_panel._hide_rotation_buttons()
            self.board_panel.update_board()
    
    def on_user_action(self, action: int):
        """Handle user action."""
        if self.game.game_over or self.game.current_player != 1 or self.ai_thinking:
            return
        
        try:
            # Validate action
            valid_actions = self.game.get_valid_actions()
            if action not in valid_actions:
                wx.MessageBox("Invalid move. Please try again.", "Invalid Move", 
                             wx.OK | wx.ICON_WARNING)
                self.board_panel.waiting_for_rotation = False
                self.board_panel.selected_position = None
                self.board_panel.update_board()
                return
            
            # Execute user move
            self.game.step(action)
            
            # Update UI
            self.board_panel.update_board()
            self._update_game_info()
            
            # Check if game is over
            if self.game.game_over:
                return
            
            # AI's turn
            if self.game.current_player == 2:
                self.make_ai_move()
        
        except Exception as e:
            wx.MessageBox(f"Error executing move: {str(e)}", "Move Error", 
                         wx.OK | wx.ICON_ERROR)
            self.board_panel.waiting_for_rotation = False
            self.board_panel.selected_position = None
            self.board_panel.update_board()
    
    def make_ai_move(self):
        """Make AI move in a separate thread."""
        if self.game.game_over or self.game.current_player != 2 or self.ai_thinking:
            return
        
        if self.mcts is None:
            return
        
        # Start tracking AI thinking time
        self.ai_thinking = True
        self.ai_turn_start_time = time.time()
        self.board_panel.update_board()
        
        # Run AI move in background thread
        def ai_move_thread():
            try:
                if self.mcts is None:
                    wx.CallAfter(self._ai_move_complete, None)
                    return
                
                state = self.game.get_state()
                valid_actions = self.game.get_valid_actions()
                
                if not valid_actions:
                    wx.CallAfter(self._ai_move_complete, None)
                    return
                
                # Get AI action (deterministic, no noise for playing)
                action = self.mcts.get_action(
                    state, 
                    valid_actions, 
                    temperature=0.0, 
                    add_noise=False
                )
                
                wx.CallAfter(self._ai_move_complete, action)
            
            except Exception as e:
                wx.CallAfter(self._ai_move_error, str(e))
        
        thread = threading.Thread(target=ai_move_thread, daemon=True)
        thread.start()
    
    def _ai_move_complete(self, action: Optional[int]):
        """Handle completion of AI move."""
        # Update AI thinking time
        if self.ai_turn_start_time is not None:
            turn_time = time.time() - self.ai_turn_start_time
            self.ai_total_time += turn_time
            self.ai_turn_start_time = None
        
        self.ai_thinking = False
        self._update_ai_time_labels()
        
        if action is None or self.game.game_over:
            self.board_panel.update_board()
            return
        
        try:
            # Validate action
            valid_actions = self.game.get_valid_actions()
            if action not in valid_actions:
                # Fallback to random valid action
                if valid_actions:
                    action = int(np.random.choice(valid_actions))
                else:
                    self.board_panel.update_board()
                    return
            
            # Execute AI move
            self.game.step(int(action))
            
            # Decode action for display
            row, col, quadrant, direction = decode_action(int(action))
            dir_str = "clockwise" if direction == 0 else "counter-clockwise"
            
            # Update UI
            self.board_panel.update_board()
            self._update_game_info()
            
            # Show AI move info
            wx.MessageBox(
                f"AI played:\nPosition: ({row}, {col})\nRotate quadrant {quadrant} {dir_str}",
                "AI Move",
                wx.OK | wx.ICON_INFORMATION
            )
        
        except Exception as e:
            wx.MessageBox(f"Error executing AI move: {str(e)}", "Move Error", 
                         wx.OK | wx.ICON_ERROR)
            self.board_panel.update_board()
    
    def _ai_move_error(self, error: str):
        """Handle AI move error."""
        # Update AI thinking time even on error
        if self.ai_turn_start_time is not None:
            turn_time = time.time() - self.ai_turn_start_time
            self.ai_total_time += turn_time
            self.ai_turn_start_time = None
        
        self.ai_thinking = False
        self._update_ai_time_labels()
        wx.MessageBox(f"AI move error: {error}", "AI Error", wx.OK | wx.ICON_ERROR)
        self.board_panel.update_board()
    
    def _update_game_info(self):
        """Update game info display."""
        if self.game.game_over:
            if self.game.winner == 1:
                status = "Game Over - You Win!"
            elif self.game.winner == 2:
                status = "Game Over - AI Wins!"
            else:
                status = "Game Over - Draw!"
            self.game_info_label.SetLabel(f"Game Status:\n{status}")
        else:
            status = "In Progress"
            self.game_info_label.SetLabel(f"Game Status:\n{status}")
        
        player_name = "You (Red)" if self.game.current_player == 1 else "AI (Blue)"
        self.current_player_label.SetLabel(f"Current Player: {player_name}")
        self.move_count_label.SetLabel(f"Moves: {self.game.move_count}")
    
    def _start_thinking_timer(self):
        """Start timer for updating AI thinking time display."""
        self.ai_thinking_timer = wx.Timer(self)
        self.Bind(wx.EVT_TIMER, self._on_thinking_timer, self.ai_thinking_timer)
        self.ai_thinking_timer.Start(100)  # Update every 100ms
    
    def _on_thinking_timer(self, event):
        """Handle timer event to update AI thinking time display."""
        if self.ai_thinking:
            self._update_ai_time_labels()
    
    def _update_ai_time_labels(self):
        """Update AI thinking time labels."""
        # Calculate current turn time
        if self.ai_thinking and self.ai_turn_start_time is not None:
            current_turn_time = time.time() - self.ai_turn_start_time
        else:
            current_turn_time = 0.0
        
        # Update labels
        if self.ai_thinking:
            self.ai_current_turn_label.SetLabel(f"Current Turn: {current_turn_time:.2f}s")
        else:
            self.ai_current_turn_label.SetLabel("Current Turn: 0.0s")
        
        self.ai_total_time_label.SetLabel(f"Total Time: {self.ai_total_time:.2f}s")
    
    def on_close(self, event):
        """Handle window close event."""
        # Stop timer
        if self.ai_thinking_timer:
            self.ai_thinking_timer.Stop()
        self.Destroy()


class PlayApp(wx.App):
    """Application class."""
    
    def OnInit(self):
        frame = PlayFrame()
        frame.Show()
        return True


def main():
    """Main entry point."""
    app = PlayApp()
    app.MainLoop()


if __name__ == "__main__":
    main()
