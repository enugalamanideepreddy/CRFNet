"""Tests for the CLI functionality."""

import pytest
from unittest.mock import patch, MagicMock
import sys
from io import StringIO

from crfnet.cli import main, create_parser


class TestCLIParser:
    """Test cases for command line argument parsing."""
    
    def test_parser_creation(self):
        """Test that parser is created successfully."""
        parser = create_parser()
        assert parser is not None
    
    def test_no_command_shows_help(self, capsys):
        """Test that no command shows help."""
        result = main([])
        assert result == 1
    
    def test_train_command_parsing(self):
        """Test parsing of train command arguments."""
        parser = create_parser()
        args = parser.parse_args(['train', '--input-dim', '20', '--epochs', '50'])
        
        assert args.command == 'train'
        assert args.input_dim == 20
        assert args.epochs == 50
        assert args.hidden_dim == 64  # default
        assert args.output_dim == 5   # default
    
    def test_predict_command_parsing(self):
        """Test parsing of predict command arguments."""
        parser = create_parser()
        args = parser.parse_args(['predict', '--model', 'test.pkl', '--input', '1,2,3'])
        
        assert args.command == 'predict'
        assert args.model == 'test.pkl'
        assert args.input == '1,2,3'
    
    def test_demo_command_parsing(self):
        """Test parsing of demo command arguments."""
        parser = create_parser()
        args = parser.parse_args(['demo', '--samples', '200'])
        
        assert args.command == 'demo'
        assert args.samples == 200
        assert args.input_dim == 10  # default
        assert args.output_dim == 5  # default
    
    def test_info_command_parsing(self):
        """Test parsing of info command."""
        parser = create_parser()
        args = parser.parse_args(['info'])
        
        assert args.command == 'info'


class TestCLICommands:
    """Test cases for CLI command execution."""
    
    @patch('crfnet.cli.CRFNet')
    @patch('crfnet.cli.create_sample_data')
    def test_train_command(self, mock_create_data, mock_crfnet, capsys):
        """Test train command execution."""
        # Mock the model and data
        mock_model = MagicMock()
        mock_model.fit.return_value = {'loss': [0.5, 0.3], 'accuracy': [0.6, 0.8]}
        mock_crfnet.return_value = mock_model
        mock_create_data.return_value = (MagicMock(), MagicMock())
        
        # Run train command
        result = main(['train', '--epochs', '2', '--quiet'])
        
        # Check that model was created and trained
        mock_crfnet.assert_called_once()
        mock_model.fit.assert_called_once()
        mock_model.save_model.assert_called_once()
        
        assert result == 0
    
    @patch('crfnet.cli.CRFNet')
    def test_predict_command_with_input(self, mock_crfnet):
        """Test predict command with input data."""
        # Mock the model
        mock_model = MagicMock()
        mock_model.input_dim = 5
        mock_model.output_dim = 3
        mock_model.process.return_value = {
            'predictions': [1],
            'probabilities': [[0.1, 0.8, 0.1]],
            'confidence': [0.8],
            'input_shape': (1, 5),
            'model_info': {'input_dim': 5, 'output_dim': 3, 'is_trained': True}
        }
        mock_crfnet.return_value = mock_model
        
        # Run predict command
        result = main(['predict', '--model', 'test.pkl', '--input', '1,2,3,4,5'])
        
        # Check that model was loaded and used for prediction
        mock_model.load_model.assert_called_once_with('test.pkl')
        mock_model.process.assert_called_once()
        
        assert result == 0
    
    @patch('crfnet.cli.CRFNet')
    def test_predict_command_file_not_found(self, mock_crfnet):
        """Test predict command with non-existent model file."""
        # Mock the model to raise FileNotFoundError
        mock_model = MagicMock()
        mock_model.load_model.side_effect = FileNotFoundError()
        mock_crfnet.return_value = mock_model
        
        # Run predict command
        result = main(['predict', '--model', 'nonexistent.pkl'])
        
        assert result == 1
    
    @patch('crfnet.cli.CRFNet')
    @patch('crfnet.cli.create_sample_data')
    def test_demo_command(self, mock_create_data, mock_crfnet):
        """Test demo command execution."""
        # Mock the model and data
        mock_model = MagicMock()
        mock_model.fit.return_value = {'loss': [0.5], 'accuracy': [0.8]}
        mock_model.predict.return_value = [0, 1, 2, 1, 0]
        mock_crfnet.return_value = mock_model
        
        # Mock data returns
        mock_create_data.side_effect = [
            (MagicMock(), MagicMock()),  # Training data
            (MagicMock(), [0, 1, 2, 1, 0])  # Test data
        ]
        
        # Run demo command
        result = main(['demo', '--samples', '10'])
        
        # Check that model was created and trained
        mock_crfnet.assert_called_once()
        mock_model.fit.assert_called_once()
        mock_model.predict.assert_called_once()
        
        assert result == 0
    
    @patch('crfnet.cli.__version__', '0.1.0')
    @patch('crfnet.cli.__author__', 'Test Author')
    @patch('crfnet.cli.__email__', 'test@example.com')
    def test_info_command(self, capsys):
        """Test info command execution."""
        result = main(['info'])
        
        captured = capsys.readouterr()
        assert 'CRFNet Package Information' in captured.out
        assert '0.1.0' in captured.out
        assert 'Test Author' in captured.out
        assert 'test@example.com' in captured.out
        
        assert result == 0
    
    def test_unknown_command(self):
        """Test handling of unknown command."""
        result = main(['unknown'])
        assert result == 1
    
    @patch('crfnet.cli.CRFNet')
    def test_keyboard_interrupt(self, mock_crfnet):
        """Test handling of keyboard interrupt."""
        # Mock the model to raise KeyboardInterrupt
        mock_model = MagicMock()
        mock_model.fit.side_effect = KeyboardInterrupt()
        mock_crfnet.return_value = mock_model
        
        result = main(['train', '--epochs', '1'])
        assert result == 1
    
    @patch('crfnet.cli.CRFNet')
    def test_general_exception(self, mock_crfnet):
        """Test handling of general exceptions."""
        # Mock the model to raise a general exception
        mock_model = MagicMock()
        mock_model.fit.side_effect = RuntimeError("Test error")
        mock_crfnet.return_value = mock_model
        
        result = main(['train', '--epochs', '1'])
        assert result == 1


class TestCLIEdgeCases:
    """Test edge cases and error conditions."""
    
    def test_predict_invalid_input_format(self):
        """Test predict command with invalid input format."""
        result = main(['predict', '--model', 'test.pkl', '--input', 'invalid,input,format,a'])
        assert result == 1
    
    @patch('crfnet.cli.CRFNet')
    @patch('crfnet.cli.create_sample_data')
    def test_train_with_all_options(self, mock_create_data, mock_crfnet):
        """Test train command with all options specified."""
        mock_model = MagicMock()
        mock_model.fit.return_value = {'loss': [0.5], 'accuracy': [0.8]}
        mock_crfnet.return_value = mock_model
        mock_create_data.return_value = (MagicMock(), MagicMock())
        
        result = main([
            'train',
            '--input-dim', '15',
            '--hidden-dim', '32',
            '--output-dim', '7',
            '--epochs', '10',
            '--learning-rate', '0.001',
            '--batch-size', '16',
            '--samples', '500',
            '--output', 'custom_model.pkl',
            '--quiet'
        ])
        
        # Check that CRFNet was called with correct parameters
        mock_crfnet.assert_called_once_with(
            input_dim=15,
            hidden_dim=32,
            output_dim=7,
            learning_rate=0.001
        )
        
        # Check that data was generated with correct parameters
        mock_create_data.assert_called_once_with(
            n_samples=500,
            input_dim=15,
            n_classes=7
        )
        
        # Check that model was saved with custom filename
        mock_model.save_model.assert_called_once_with('custom_model.pkl')
        
        assert result == 0


# Integration-style tests that don't mock everything
class TestCLIIntegration:
    """Integration tests for CLI functionality."""
    
    def test_help_output(self, capsys):
        """Test that help output is generated correctly."""
        with pytest.raises(SystemExit):
            main(['--help'])
        
        captured = capsys.readouterr()
        assert 'CRFNet - Conditional Random Field Network' in captured.out
        assert 'train' in captured.out
        assert 'predict' in captured.out
        assert 'demo' in captured.out
        assert 'info' in captured.out
    
    def test_train_help(self, capsys):
        """Test train command help."""
        with pytest.raises(SystemExit):
            main(['train', '--help'])
        
        captured = capsys.readouterr()
        assert 'Train a CRFNet model' in captured.out
        assert '--input-dim' in captured.out
        assert '--epochs' in captured.out
    
    def test_predict_help(self, capsys):
        """Test predict command help."""
        with pytest.raises(SystemExit):
            main(['predict', '--help'])
        
        captured = capsys.readouterr()
        assert 'Make predictions with a trained model' in captured.out
        assert '--model' in captured.out
        assert '--input' in captured.out
