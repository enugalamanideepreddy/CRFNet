"""Command line interface for CRFNet."""

import argparse
import sys
from typing import Optional
import numpy as np

from .core import CRFNet, create_sample_data


def create_parser() -> argparse.ArgumentParser:
    """Create the command line argument parser."""
    parser = argparse.ArgumentParser(
        description="CRFNet - Conditional Random Field Network",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  crfnet train --input-dim 10 --output-dim 5 --epochs 100
  crfnet predict --model model.pkl --data data.csv
  crfnet demo --samples 100
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train a CRFNet model')
    train_parser.add_argument('--input-dim', type=int, default=10,
                             help='Input dimension (default: 10)')
    train_parser.add_argument('--hidden-dim', type=int, default=64,
                             help='Hidden dimension (default: 64)')
    train_parser.add_argument('--output-dim', type=int, default=5,
                             help='Output dimension (default: 5)')
    train_parser.add_argument('--epochs', type=int, default=100,
                             help='Number of training epochs (default: 100)')
    train_parser.add_argument('--learning-rate', type=float, default=0.01,
                             help='Learning rate (default: 0.01)')
    train_parser.add_argument('--batch-size', type=int, default=32,
                             help='Batch size (default: 32)')
    train_parser.add_argument('--samples', type=int, default=1000,
                             help='Number of training samples to generate (default: 1000)')
    train_parser.add_argument('--output', type=str, default='crfnet_model.pkl',
                             help='Output model file (default: crfnet_model.pkl)')
    train_parser.add_argument('--quiet', action='store_true',
                             help='Suppress training output')
    
    # Predict command
    predict_parser = subparsers.add_parser('predict', help='Make predictions with a trained model')
    predict_parser.add_argument('--model', type=str, required=True,
                               help='Path to trained model file')
    predict_parser.add_argument('--input', type=str,
                               help='Input data (comma-separated values or file path)')
    predict_parser.add_argument('--samples', type=int, default=10,
                               help='Number of random samples to generate if no input provided')
    
    # Demo command
    demo_parser = subparsers.add_parser('demo', help='Run a demonstration')
    demo_parser.add_argument('--samples', type=int, default=100,
                            help='Number of samples for demo (default: 100)')
    demo_parser.add_argument('--input-dim', type=int, default=10,
                            help='Input dimension (default: 10)')
    demo_parser.add_argument('--output-dim', type=int, default=5,
                            help='Output dimension (default: 5)')
    
    # Info command
    info_parser = subparsers.add_parser('info', help='Show package information')
    
    return parser


def train_command(args) -> None:
    """Execute the train command."""
    print(f"Training CRFNet model...")
    print(f"  Input dimension: {args.input_dim}")
    print(f"  Hidden dimension: {args.hidden_dim}")
    print(f"  Output dimension: {args.output_dim}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Training samples: {args.samples}")
    
    # Create model
    model = CRFNet(
        input_dim=args.input_dim,
        hidden_dim=args.hidden_dim,
        output_dim=args.output_dim,
        learning_rate=args.learning_rate
    )
    
    # Generate training data
    print("Generating training data...")
    X, y = create_sample_data(
        n_samples=args.samples,
        input_dim=args.input_dim,
        n_classes=args.output_dim
    )
    
    # Train model
    print("Training model...")
    history = model.fit(
        X, y,
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=not args.quiet
    )
    
    # Save model
    model.save_model(args.output)
    
    # Print final results
    final_loss = history['loss'][-1]
    final_accuracy = history['accuracy'][-1]
    print(f"\nTraining completed!")
    print(f"Final loss: {final_loss:.4f}")
    print(f"Final accuracy: {final_accuracy:.4f}")
    print(f"Model saved to: {args.output}")


def predict_command(args) -> None:
    """Execute the predict command."""
    print(f"Loading model from {args.model}...")
    
    # Load model
    model = CRFNet()
    try:
        model.load_model(args.model)
    except FileNotFoundError:
        print(f"Error: Model file '{args.model}' not found.")
        sys.exit(1)
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    # Prepare input data
    if args.input:
        try:
            # Try to parse as comma-separated values
            data = np.array([float(x.strip()) for x in args.input.split(',')])
            data = data.reshape(1, -1)
        except ValueError:
            print(f"Error: Could not parse input data '{args.input}'")
            print("Expected comma-separated numerical values")
            sys.exit(1)
    else:
        # Generate random sample data
        print(f"Generating {args.samples} random samples for prediction...")
        data, _ = create_sample_data(
            n_samples=args.samples,
            input_dim=model.input_dim,
            n_classes=model.output_dim
        )
    
    # Make predictions
    print("Making predictions...")
    results = model.process(data)
    
    # Display results
    print("\nPrediction Results:")
    print(f"Input shape: {results['input_shape']}")
    print(f"Predictions: {results['predictions']}")
    print(f"Confidence scores: {[f'{c:.4f}' for c in results['confidence']]}")
    
    if len(results['predictions']) <= 10:  # Show probabilities for small datasets
        print("Class probabilities:")
        for i, probs in enumerate(results['probabilities']):
            print(f"  Sample {i+1}: {[f'{p:.4f}' for p in probs]}")


def demo_command(args) -> None:
    """Execute the demo command."""
    print("CRFNet Demo")
    print("=" * 50)
    
    # Create model
    print(f"Creating CRFNet model with {args.input_dim} input dims and {args.output_dim} output classes...")
    model = CRFNet(
        input_dim=args.input_dim,
        output_dim=args.output_dim,
        hidden_dim=32
    )
    
    # Generate demo data
    print(f"Generating {args.samples} training samples...")
    X_train, y_train = create_sample_data(
        n_samples=args.samples,
        input_dim=args.input_dim,
        n_classes=args.output_dim
    )
    
    print(f"Generating 20 test samples...")
    X_test, y_test = create_sample_data(
        n_samples=20,
        input_dim=args.input_dim,
        n_classes=args.output_dim,
        random_state=123
    )
    
    # Train model
    print("Training model (50 epochs)...")
    history = model.fit(X_train, y_train, epochs=50, verbose=False)
    
    # Test model
    print("Testing model...")
    test_predictions = model.predict(X_test)
    test_accuracy = np.mean(test_predictions == y_test)
    
    # Show results
    print(f"\nDemo Results:")
    print(f"Training samples: {args.samples}")
    print(f"Test samples: 20")
    print(f"Final training loss: {history['loss'][-1]:.4f}")
    print(f"Final training accuracy: {history['accuracy'][-1]:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    
    # Show some predictions
    print(f"\nSample predictions (first 5 test samples):")
    for i in range(min(5, len(test_predictions))):
        print(f"  True: {y_test[i]}, Predicted: {test_predictions[i]}")
    
    print("\nDemo completed successfully!")


def info_command(args) -> None:
    """Execute the info command."""
    from . import __version__, __author__, __email__
    
    print("CRFNet Package Information")
    print("=" * 30)
    print(f"Version: {__version__}")
    print(f"Author: {__author__}")
    print(f"Email: {__email__}")
    print("")
    print("Description: A Python package for Conditional Random Field Networks")
    print("")
    print("Features:")
    print("  - Modern Python implementation")
    print("  - Simple and intuitive API")
    print("  - Built-in training and prediction")
    print("  - Command line interface")
    print("  - Comprehensive testing")
    print("")
    print("For more information, visit: https://github.com/yourusername/crfnet")


def main(argv: Optional[list] = None) -> int:
    """Main entry point for the CLI."""
    parser = create_parser()
    args = parser.parse_args(argv)
    
    if not args.command:
        parser.print_help()
        return 1
    
    try:
        if args.command == 'train':
            train_command(args)
        elif args.command == 'predict':
            predict_command(args)
        elif args.command == 'demo':
            demo_command(args)
        elif args.command == 'info':
            info_command(args)
        else:
            print(f"Unknown command: {args.command}")
            return 1
        
        return 0
    
    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
        return 1
    except Exception as e:
        print(f"Error: {e}")
        return 1


if __name__ == '__main__':
    sys.exit(main())
