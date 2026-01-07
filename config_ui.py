"""
Configuration UI for Pentago AlphaZero training.
Allows editing config.yaml through a graphical interface.
"""
import wx
import yaml
from pathlib import Path
from typing import Dict, Any


class ConfigFrame(wx.Frame):
    def __init__(self, parent=None):
        super().__init__(parent, title="Pentago AlphaZero Configuration", size=wx.Size(1000, 700))
        
        self.config_path = Path(__file__).parent / 'config.yaml'
        self.config = self.load_config()
        self.preset_values = self.get_preset_values()
        
        # Main panel
        main_panel = wx.Panel(self)
        main_sizer = wx.BoxSizer(wx.VERTICAL)
        
        # Preset selection (full width at top)
        self.create_preset_section(main_panel, main_sizer)
        
        # Create scrollable panel for configuration sections
        self.scrolled_panel = wx.ScrolledWindow(main_panel)
        self.scrolled_panel.SetScrollRate(10, 10)
        scroll_sizer = wx.BoxSizer(wx.HORIZONTAL)
        
        # Create two columns
        left_column = wx.BoxSizer(wx.VERTICAL)
        right_column = wx.BoxSizer(wx.VERTICAL)
        
        # Left column sections
        self.create_game_section(left_column)
        self.create_neural_network_section(left_column)
        self.create_mcts_section(left_column)
        self.create_training_section(left_column)
        
        # Right column sections
        self.create_self_play_section(right_column)
        self.create_evaluation_section(right_column)
        self.create_checkpointing_section(right_column)
        self.create_logging_section(right_column)
        
        # Add columns to scrollable panel
        scroll_sizer.Add(left_column, 1, wx.EXPAND | wx.ALL, 5)
        scroll_sizer.Add(right_column, 1, wx.EXPAND | wx.ALL, 5)
        
        self.scrolled_panel.SetSizer(scroll_sizer)
        self.scrolled_panel.FitInside()  # Enable scrolling
        
        # Add scrollable panel to main sizer
        main_sizer.Add(self.scrolled_panel, 1, wx.EXPAND | wx.ALL, 5)
        
        # Buttons (full width at bottom)
        self.create_button_section(main_panel, main_sizer)
        
        main_panel.SetSizer(main_sizer)
        self.Centre()
        self.Show()
        
        # Update UI with current config
        self.update_ui_from_config()
        
        # Update scrollable panel size after UI is populated
        self.scrolled_panel.FitInside()
    
    def load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if not self.config_path.exists():
            return self.get_preset_values()['recommended']
        
        with open(self.config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def save_config(self):
        """Save configuration to YAML file."""
        self.update_config_from_ui()
        with open(self.config_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False, sort_keys=False)
        wx.MessageBox("Configuration saved successfully!", "Success", wx.OK | wx.ICON_INFORMATION)
    
    def get_preset_values(self) -> Dict[str, Dict[str, Any]]:
        """Get preset configuration values."""
        import os
        
        cpu_count = os.cpu_count() or 1
        num_workers_80 = max(1, int(cpu_count * 0.8))
        num_workers_50 = max(1, int(cpu_count * 0.5))
        
        return {
            'low': {
                'game': {
                    'board_size': 9,
                    'quadrant_size': 3,
                    'num_quadrants': 9,
                    'win_length': 5,
                    'action_size': 1458
                },
                'neural_network': {
                    'num_res_blocks': 4,
                    'num_filters': 64,
                    'value_head_size': 128
                },
                'mcts': {
                    'num_simulations': 100,
                    'c_puct': 5.0,
                    'dirichlet_alpha': 0.3,
                    'dirichlet_epsilon': 0.25,
                    'temperature': 1.0,
                    'temperature_threshold': 10
                },
                'training': {
                    'learning_rate': 0.001,
                    'batch_size': 64,
                    'epochs_per_update': 3,
                    'weight_decay': 0.0001,
                    'momentum': 0.9
                },
                'self_play': {
                    'num_games_per_iteration': 25,
                    'num_iterations': 100,
                    'num_workers_percent': 50
                },
                'evaluation': {
                    'eval_games': 10,
                    'eval_frequency': 5
                },
                'checkpointing': {
                    'checkpoint_dir': 'checkpoints',
                    'checkpoint_frequency': 5,
                    'best_model_path': 'checkpoints/best_model.pth'
                },
                'logging': {
                    'log_dir': 'logs',
                    'log_frequency': 1
                }
            },
            'medium': {
                'game': {
                    'board_size': 9,
                    'quadrant_size': 3,
                    'num_quadrants': 9,
                    'win_length': 5,
                    'action_size': 1458
                },
                'neural_network': {
                    'num_res_blocks': 6,
                    'num_filters': 128,
                    'value_head_size': 256
                },
                'mcts': {
                    'num_simulations': 200,
                    'c_puct': 5.0,
                    'dirichlet_alpha': 0.3,
                    'dirichlet_epsilon': 0.25,
                    'temperature': 1.0,
                    'temperature_threshold': 10
                },
                'training': {
                    'learning_rate': 0.001,
                    'batch_size': 128,
                    'epochs_per_update': 5,
                    'weight_decay': 0.0001,
                    'momentum': 0.9
                },
                'self_play': {
                    'num_games_per_iteration': 50,
                    'num_iterations': 200,
                    'num_workers_percent': 70
                },
                'evaluation': {
                    'eval_games': 12,
                    'eval_frequency': 10
                },
                'checkpointing': {
                    'checkpoint_dir': 'checkpoints',
                    'checkpoint_frequency': 10,
                    'best_model_path': 'checkpoints/best_model.pth'
                },
                'logging': {
                    'log_dir': 'logs',
                    'log_frequency': 1
                }
            },
            'high': {
                'game': {
                    'board_size': 9,
                    'quadrant_size': 3,
                    'num_quadrants': 9,
                    'win_length': 5,
                    'action_size': 1458
                },
                'neural_network': {
                    'num_res_blocks': 10,
                    'num_filters': 256,
                    'value_head_size': 512
                },
                'mcts': {
                    'num_simulations': 800,
                    'c_puct': 5.0,
                    'dirichlet_alpha': 0.3,
                    'dirichlet_epsilon': 0.25,
                    'temperature': 1.0,
                    'temperature_threshold': 10
                },
                'training': {
                    'learning_rate': 0.001,
                    'batch_size': 256,
                    'epochs_per_update': 10,
                    'weight_decay': 0.0001,
                    'momentum': 0.9
                },
                'self_play': {
                    'num_games_per_iteration': 320,
                    'num_iterations': 1000,
                    'num_workers_percent': 90
                },
                'evaluation': {
                    'eval_games': 20,
                    'eval_frequency': 10
                },
                'checkpointing': {
                    'checkpoint_dir': 'checkpoints',
                    'checkpoint_frequency': 10,
                    'best_model_path': 'checkpoints/best_model.pth'
                },
                'logging': {
                    'log_dir': 'logs',
                    'log_frequency': 1
                }
            },
            'recommended': {
                'game': {
                    'board_size': 9,
                    'quadrant_size': 3,
                    'num_quadrants': 9,
                    'win_length': 5,
                    'action_size': 1458
                },
                'neural_network': {
                    'num_res_blocks': 6,
                    'num_filters': 128,
                    'value_head_size': 256
                },
                'mcts': {
                    'num_simulations': 400,
                    'c_puct': 5.0,
                    'dirichlet_alpha': 0.3,
                    'dirichlet_epsilon': 0.25,
                    'temperature': 1.0,
                    'temperature_threshold': 10
                },
                'training': {
                    'learning_rate': 0.001,
                    'batch_size': 102,
                    'epochs_per_update': 5,
                    'weight_decay': 0.0001,
                    'momentum': 0.9
                },
                'self_play': {
                    'num_games_per_iteration': 100,
                    'num_iterations': 500,
                    'num_workers_percent': 80
                },
                'evaluation': {
                    'eval_games': 12,
                    'eval_frequency': 10
                },
                'checkpointing': {
                    'checkpoint_dir': 'checkpoints',
                    'checkpoint_frequency': 10,
                    'best_model_path': 'checkpoints/best_model.pth'
                },
                'logging': {
                    'log_dir': 'logs',
                    'log_frequency': 1
                }
            }
        }
    
    def create_preset_section(self, parent, parent_sizer):
        """Create preset selection section."""
        box = wx.StaticBox(parent, label="Preset Selection")
        box_sizer = wx.StaticBoxSizer(box, wx.VERTICAL)
        
        preset_sizer = wx.BoxSizer(wx.HORIZONTAL)
        preset_label = wx.StaticText(parent, label="Preset:")
        self.preset_combo = wx.ComboBox(parent, choices=['low', 'medium', 'high', 'recommended', 'custom'],
                                        style=wx.CB_READONLY)
        self.preset_combo.SetSelection(4)  # Default to custom
        self.preset_combo.Bind(wx.EVT_COMBOBOX, self.on_preset_change)
        
        preset_sizer.Add(preset_label, 0, wx.ALL | wx.ALIGN_CENTER_VERTICAL, 5)
        preset_sizer.Add(self.preset_combo, 1, wx.ALL | wx.EXPAND, 5)
        
        box_sizer.Add(preset_sizer, 0, wx.EXPAND)
        parent_sizer.Add(box_sizer, 0, wx.EXPAND | wx.ALL, 5)
    
    def create_game_section(self, parent_sizer):
        """Create game configuration section."""
        box = wx.StaticBox(self.scrolled_panel, label="Game Configuration")
        box_sizer = wx.StaticBoxSizer(box, wx.VERTICAL)
        
        grid = wx.FlexGridSizer(5, 2, 5, 5)
        grid.AddGrowableCol(1, 1)
        
        self.game_controls = {}
        for key in ['board_size', 'quadrant_size', 'num_quadrants', 'win_length', 'action_size']:
            label = wx.StaticText(self.scrolled_panel, label=key.replace('_', ' ').title() + ":")
            ctrl = wx.SpinCtrl(self.scrolled_panel, min=1, max=10000)
            self.game_controls[key] = ctrl
            grid.Add(label, 0, wx.ALIGN_CENTER_VERTICAL)
            grid.Add(ctrl, 1, wx.EXPAND)
        
        box_sizer.Add(grid, 0, wx.EXPAND | wx.ALL, 5)
        parent_sizer.Add(box_sizer, 0, wx.EXPAND | wx.ALL, 5)
    
    def create_neural_network_section(self, parent_sizer):
        """Create neural network configuration section."""
        box = wx.StaticBox(self.scrolled_panel, label="Neural Network Configuration")
        box_sizer = wx.StaticBoxSizer(box, wx.VERTICAL)
        
        grid = wx.FlexGridSizer(3, 2, 5, 5)
        grid.AddGrowableCol(1, 1)
        
        self.nn_controls = {}
        for key in ['num_res_blocks', 'num_filters', 'value_head_size']:
            label = wx.StaticText(self.scrolled_panel, label=key.replace('_', ' ').title() + ":")
            ctrl = wx.SpinCtrl(self.scrolled_panel, min=1, max=10000)
            self.nn_controls[key] = ctrl
            grid.Add(label, 0, wx.ALIGN_CENTER_VERTICAL)
            grid.Add(ctrl, 1, wx.EXPAND)
        
        box_sizer.Add(grid, 0, wx.EXPAND | wx.ALL, 5)
        parent_sizer.Add(box_sizer, 0, wx.EXPAND | wx.ALL, 5)
    
    def create_mcts_section(self, parent_sizer):
        """Create MCTS configuration section."""
        box = wx.StaticBox(self.scrolled_panel, label="MCTS Configuration")
        box_sizer = wx.StaticBoxSizer(box, wx.VERTICAL)
        
        grid = wx.FlexGridSizer(6, 2, 5, 5)
        grid.AddGrowableCol(1, 1)
        
        self.mcts_controls = {}
        float_keys = ['c_puct', 'dirichlet_alpha', 'dirichlet_epsilon', 'temperature']
        int_keys = ['num_simulations', 'temperature_threshold']
        
        for key in int_keys:
            label = wx.StaticText(self.scrolled_panel, label=key.replace('_', ' ').title() + ":")
            ctrl = wx.SpinCtrl(self.scrolled_panel, min=1, max=10000)
            self.mcts_controls[key] = ctrl
            grid.Add(label, 0, wx.ALIGN_CENTER_VERTICAL)
            grid.Add(ctrl, 1, wx.EXPAND)
        
        for key in float_keys:
            label = wx.StaticText(self.scrolled_panel, label=key.replace('_', ' ').title() + ":")
            ctrl = wx.SpinCtrlDouble(self.scrolled_panel, min=0, max=100, inc=0.01)
            ctrl.SetDigits(3)
            self.mcts_controls[key] = ctrl
            grid.Add(label, 0, wx.ALIGN_CENTER_VERTICAL)
            grid.Add(ctrl, 1, wx.EXPAND)
        
        box_sizer.Add(grid, 0, wx.EXPAND | wx.ALL, 5)
        parent_sizer.Add(box_sizer, 0, wx.EXPAND | wx.ALL, 5)
    
    def create_training_section(self, parent_sizer):
        """Create training configuration section."""
        box = wx.StaticBox(self.scrolled_panel, label="Training Configuration")
        box_sizer = wx.StaticBoxSizer(box, wx.VERTICAL)
        
        grid = wx.FlexGridSizer(5, 2, 5, 5)
        grid.AddGrowableCol(1, 1)
        
        self.training_controls = {}
        float_keys = ['learning_rate', 'weight_decay', 'momentum']
        int_keys = ['batch_size', 'epochs_per_update']
        
        for key in int_keys:
            label = wx.StaticText(self.scrolled_panel, label=key.replace('_', ' ').title() + ":")
            ctrl = wx.SpinCtrl(self.scrolled_panel, min=1, max=10000)
            self.training_controls[key] = ctrl
            grid.Add(label, 0, wx.ALIGN_CENTER_VERTICAL)
            grid.Add(ctrl, 1, wx.EXPAND)
        
        for key in float_keys:
            label = wx.StaticText(self.scrolled_panel, label=key.replace('_', ' ').title() + ":")
            if key == 'learning_rate':
                ctrl = wx.SpinCtrlDouble(self.scrolled_panel, min=0.00001, max=1.0, inc=0.0001)
                ctrl.SetDigits(5)
            elif key == 'weight_decay':
                ctrl = wx.SpinCtrlDouble(self.scrolled_panel, min=0.0, max=0.01, inc=0.0001)
                ctrl.SetDigits(5)
            else:
                ctrl = wx.SpinCtrlDouble(self.scrolled_panel, min=0.0, max=1.0, inc=0.01)
                ctrl.SetDigits(3)
            self.training_controls[key] = ctrl
            grid.Add(label, 0, wx.ALIGN_CENTER_VERTICAL)
            grid.Add(ctrl, 1, wx.EXPAND)
        
        box_sizer.Add(grid, 0, wx.EXPAND | wx.ALL, 5)
        parent_sizer.Add(box_sizer, 0, wx.EXPAND | wx.ALL, 5)
    
    def create_self_play_section(self, parent_sizer):
        """Create self-play configuration section."""
        box = wx.StaticBox(self.scrolled_panel, label="Self-Play Configuration")
        box_sizer = wx.StaticBoxSizer(box, wx.VERTICAL)
        
        grid = wx.FlexGridSizer(3, 2, 5, 5)
        grid.AddGrowableCol(1, 1)
        
        self.self_play_controls = {}
        for key in ['num_games_per_iteration', 'num_iterations']:
            label = wx.StaticText(self.scrolled_panel, label=key.replace('_', ' ').title() + ":")
            ctrl = wx.SpinCtrl(self.scrolled_panel, min=1, max=10000)
            self.self_play_controls[key] = ctrl
            grid.Add(label, 0, wx.ALIGN_CENTER_VERTICAL)
            grid.Add(ctrl, 1, wx.EXPAND)
        
        label = wx.StaticText(self.scrolled_panel, label="Num Workers Percent:")
        ctrl = wx.SpinCtrl(self.scrolled_panel, min=1, max=100)
        self.self_play_controls['num_workers_percent'] = ctrl
        grid.Add(label, 0, wx.ALIGN_CENTER_VERTICAL)
        grid.Add(ctrl, 1, wx.EXPAND)
        
        box_sizer.Add(grid, 0, wx.EXPAND | wx.ALL, 5)
        parent_sizer.Add(box_sizer, 0, wx.EXPAND | wx.ALL, 5)
    
    def create_evaluation_section(self, parent_sizer):
        """Create evaluation configuration section."""
        box = wx.StaticBox(self.scrolled_panel, label="Evaluation Configuration")
        box_sizer = wx.StaticBoxSizer(box, wx.VERTICAL)
        
        grid = wx.FlexGridSizer(2, 2, 5, 5)
        grid.AddGrowableCol(1, 1)
        
        self.eval_controls = {}
        for key in ['eval_games', 'eval_frequency']:
            label = wx.StaticText(self.scrolled_panel, label=key.replace('_', ' ').title() + ":")
            ctrl = wx.SpinCtrl(self.scrolled_panel, min=1, max=10000)
            self.eval_controls[key] = ctrl
            grid.Add(label, 0, wx.ALIGN_CENTER_VERTICAL)
            grid.Add(ctrl, 1, wx.EXPAND)
        
        box_sizer.Add(grid, 0, wx.EXPAND | wx.ALL, 5)
        parent_sizer.Add(box_sizer, 0, wx.EXPAND | wx.ALL, 5)
    
    def create_checkpointing_section(self, parent_sizer):
        """Create checkpointing configuration section."""
        box = wx.StaticBox(self.scrolled_panel, label="Checkpointing Configuration")
        box_sizer = wx.StaticBoxSizer(box, wx.VERTICAL)
        
        grid = wx.FlexGridSizer(3, 2, 5, 5)
        grid.AddGrowableCol(1, 1)
        
        self.checkpoint_controls = {}
        label = wx.StaticText(self.scrolled_panel, label="Checkpoint Dir:")
        ctrl = wx.TextCtrl(self.scrolled_panel)
        self.checkpoint_controls['checkpoint_dir'] = ctrl
        grid.Add(label, 0, wx.ALIGN_CENTER_VERTICAL)
        grid.Add(ctrl, 1, wx.EXPAND)
        
        label = wx.StaticText(self.scrolled_panel, label="Checkpoint Frequency:")
        ctrl = wx.SpinCtrl(self.scrolled_panel, min=1, max=10000)
        self.checkpoint_controls['checkpoint_frequency'] = ctrl
        grid.Add(label, 0, wx.ALIGN_CENTER_VERTICAL)
        grid.Add(ctrl, 1, wx.EXPAND)
        
        label = wx.StaticText(self.scrolled_panel, label="Best Model Path:")
        ctrl = wx.TextCtrl(self.scrolled_panel)
        self.checkpoint_controls['best_model_path'] = ctrl
        grid.Add(label, 0, wx.ALIGN_CENTER_VERTICAL)
        grid.Add(ctrl, 1, wx.EXPAND)
        
        box_sizer.Add(grid, 0, wx.EXPAND | wx.ALL, 5)
        parent_sizer.Add(box_sizer, 0, wx.EXPAND | wx.ALL, 5)
    
    def create_logging_section(self, parent_sizer):
        """Create logging configuration section."""
        box = wx.StaticBox(self.scrolled_panel, label="Logging Configuration")
        box_sizer = wx.StaticBoxSizer(box, wx.VERTICAL)
        
        grid = wx.FlexGridSizer(2, 2, 5, 5)
        grid.AddGrowableCol(1, 1)
        
        self.logging_controls = {}
        label = wx.StaticText(self.scrolled_panel, label="Log Dir:")
        ctrl = wx.TextCtrl(self.scrolled_panel)
        self.logging_controls['log_dir'] = ctrl
        grid.Add(label, 0, wx.ALIGN_CENTER_VERTICAL)
        grid.Add(ctrl, 1, wx.EXPAND)
        
        label = wx.StaticText(self.scrolled_panel, label="Log Frequency:")
        ctrl = wx.SpinCtrl(self.scrolled_panel, min=1, max=10000)
        self.logging_controls['log_frequency'] = ctrl
        grid.Add(label, 0, wx.ALIGN_CENTER_VERTICAL)
        grid.Add(ctrl, 1, wx.EXPAND)
        
        box_sizer.Add(grid, 0, wx.EXPAND | wx.ALL, 5)
        parent_sizer.Add(box_sizer, 0, wx.EXPAND | wx.ALL, 5)
    
    def create_button_section(self, parent, parent_sizer):
        """Create button section."""
        btn_sizer = wx.BoxSizer(wx.HORIZONTAL)
        
        save_btn = wx.Button(parent, label="Save Configuration")
        save_btn.Bind(wx.EVT_BUTTON, lambda e: self.save_config())
        
        load_btn = wx.Button(parent, label="Reload from File")
        load_btn.Bind(wx.EVT_BUTTON, lambda e: self.reload_config())
        
        btn_sizer.Add(save_btn, 0, wx.ALL, 5)
        btn_sizer.Add(load_btn, 0, wx.ALL, 5)
        
        parent_sizer.Add(btn_sizer, 0, wx.ALIGN_CENTER | wx.ALL, 5)
    
    def update_ui_from_config(self):
        """Update UI controls from current config."""
        # Game
        for key, ctrl in self.game_controls.items():
            ctrl.SetValue(self.config['game'][key])
        
        # Neural Network
        for key, ctrl in self.nn_controls.items():
            ctrl.SetValue(self.config['neural_network'][key])
        
        # MCTS
        for key, ctrl in self.mcts_controls.items():
            if isinstance(ctrl, wx.SpinCtrlDouble):
                ctrl.SetValue(self.config['mcts'][key])
            else:
                ctrl.SetValue(self.config['mcts'][key])
        
        # Training
        for key, ctrl in self.training_controls.items():
            if isinstance(ctrl, wx.SpinCtrlDouble):
                ctrl.SetValue(self.config['training'][key])
            else:
                ctrl.SetValue(self.config['training'][key])
        
        # Self-play
        for key, ctrl in self.self_play_controls.items():
            ctrl.SetValue(self.config['self_play'][key])
        
        # Evaluation
        for key, ctrl in self.eval_controls.items():
            ctrl.SetValue(self.config['evaluation'][key])
        
        # Checkpointing
        self.checkpoint_controls['checkpoint_dir'].SetValue(self.config['checkpointing']['checkpoint_dir'])
        self.checkpoint_controls['checkpoint_frequency'].SetValue(self.config['checkpointing']['checkpoint_frequency'])
        self.checkpoint_controls['best_model_path'].SetValue(self.config['checkpointing']['best_model_path'])
        
        # Logging
        self.logging_controls['log_dir'].SetValue(self.config['logging']['log_dir'])
        self.logging_controls['log_frequency'].SetValue(self.config['logging']['log_frequency'])
    
    def update_config_from_ui(self):
        """Update config dict from UI controls."""
        # Game
        for key, ctrl in self.game_controls.items():
            self.config['game'][key] = ctrl.GetValue()
        
        # Neural Network
        for key, ctrl in self.nn_controls.items():
            self.config['neural_network'][key] = ctrl.GetValue()
        
        # MCTS
        for key, ctrl in self.mcts_controls.items():
            if isinstance(ctrl, wx.SpinCtrlDouble):
                self.config['mcts'][key] = ctrl.GetValue()
            else:
                self.config['mcts'][key] = ctrl.GetValue()
        
        # Training
        for key, ctrl in self.training_controls.items():
            if isinstance(ctrl, wx.SpinCtrlDouble):
                self.config['training'][key] = ctrl.GetValue()
            else:
                self.config['training'][key] = ctrl.GetValue()
        
        # Self-play
        for key, ctrl in self.self_play_controls.items():
            self.config['self_play'][key] = ctrl.GetValue()
        
        # Evaluation
        for key, ctrl in self.eval_controls.items():
            self.config['evaluation'][key] = ctrl.GetValue()
        
        # Checkpointing
        self.config['checkpointing']['checkpoint_dir'] = self.checkpoint_controls['checkpoint_dir'].GetValue()
        self.config['checkpointing']['checkpoint_frequency'] = self.checkpoint_controls['checkpoint_frequency'].GetValue()
        self.config['checkpointing']['best_model_path'] = self.checkpoint_controls['best_model_path'].GetValue()
        
        # Logging
        self.config['logging']['log_dir'] = self.logging_controls['log_dir'].GetValue()
        self.config['logging']['log_frequency'] = self.logging_controls['log_frequency'].GetValue()
    
    def on_preset_change(self, event):
        """Handle preset selection change."""
        preset = self.preset_combo.GetValue()
        if preset == 'custom':
            return
        
        # Apply preset values
        preset_config = self.preset_values[preset]
        self.config = preset_config.copy()
        self.update_ui_from_config()
        
        # Keep preset selection but mark as custom if user modifies
        # This is handled implicitly - if they save, it becomes custom
    
    def reload_config(self):
        """Reload configuration from file."""
        self.config = self.load_config()
        self.update_ui_from_config()
        self.preset_combo.SetSelection(4)  # Set to custom
        self.scrolled_panel.FitInside()  # Update scrollable area
        wx.MessageBox("Configuration reloaded from file!", "Success", wx.OK | wx.ICON_INFORMATION)


def main():
    app = wx.App(False)
    frame = ConfigFrame()
    app.MainLoop()


if __name__ == "__main__":
    main()

