# CRFNet Documentation

Welcome to the CRFNet documentation!

## Overview

CRFNet is a Python package that provides a simple and intuitive implementation of Conditional Random Field Networks. It's designed to be easy to use while providing powerful functionality for machine learning tasks.

## Quick Start

### Installation

```bash
pip install crfnet
```

### Basic Usage

```python
from crfnet import CRFNet
import numpy as np

# Create model
model = CRFNet(input_dim=10, output_dim=5)

# Generate sample data
X = np.random.randn(100, 10)
y = np.random.randint(0, 5, 100)

# Train model
history = model.fit(X, y, epochs=50)

# Make predictions
predictions = model.predict(X)
probabilities = model.predict_proba(X)
```

### Command Line Interface

```bash
# Train a model
crfnet train --input-dim 10 --output-dim 5 --epochs 100

# Make predictions
crfnet predict --model model.pkl --input "1,2,3,4,5,6,7,8,9,10"

# Run a demo
crfnet demo --samples 100

# Show package info
crfnet info
```

## API Reference

### CRFNet Class

The main class for creating and training CRF networks.

#### Constructor

```python
CRFNet(input_dim=10, hidden_dim=64, output_dim=5, learning_rate=0.01)
```

**Parameters:**
- `input_dim` (int): Dimension of input features
- `hidden_dim` (int): Dimension of hidden layer
- `output_dim` (int): Number of output classes
- `learning_rate` (float): Learning rate for training

#### Methods

##### fit(X, y, epochs=100, batch_size=32, verbose=True)

Train the model on data.

**Parameters:**
- `X` (np.ndarray): Training data of shape (n_samples, input_dim)
- `y` (np.ndarray): Training labels
- `epochs` (int): Number of training epochs
- `batch_size` (int): Batch size for training
- `verbose` (bool): Whether to print training progress

**Returns:**
- `dict`: Training history with 'loss' and 'accuracy' keys

##### predict(X)

Make class predictions.

**Parameters:**
- `X` (np.ndarray): Input data of shape (n_samples, input_dim)

**Returns:**
- `np.ndarray`: Predicted class labels

##### predict_proba(X)

Predict class probabilities.

**Parameters:**
- `X` (np.ndarray): Input data of shape (n_samples, input_dim)

**Returns:**
- `np.ndarray`: Predicted probabilities of shape (n_samples, output_dim)

##### process(data)

Process input data and return comprehensive results.

**Parameters:**
- `data`: Input data (numpy array, list, or dict)

**Returns:**
- `dict`: Results including predictions, probabilities, and confidence scores

##### save_model(filepath)

Save model to file.

**Parameters:**
- `filepath` (str): Path to save the model

##### load_model(filepath)

Load model from file.

**Parameters:**
- `filepath` (str): Path to load the model from

### Utility Functions

#### create_sample_data(n_samples=100, input_dim=10, n_classes=5, random_state=42)

Generate sample data for testing.

**Parameters:**
- `n_samples` (int): Number of samples to generate
- `input_dim` (int): Dimension of input features
- `n_classes` (int): Number of output classes
- `random_state` (int): Random seed for reproducibility

**Returns:**
- `tuple`: (X, y) where X is features and y is labels

## Examples

### Training a Custom Model

```python
from crfnet import CRFNet
from crfnet.core import create_sample_data

# Create sample data
X_train, y_train = create_sample_data(n_samples=1000, input_dim=20, n_classes=3)
X_test, y_test = create_sample_data(n_samples=200, input_dim=20, n_classes=3, random_state=123)

# Create and train model
model = CRFNet(input_dim=20, hidden_dim=128, output_dim=3, learning_rate=0.001)
history = model.fit(X_train, y_train, epochs=100, batch_size=64)

# Evaluate model
test_predictions = model.predict(X_test)
test_accuracy = np.mean(test_predictions == y_test)
print(f"Test accuracy: {test_accuracy:.4f}")

# Save model
model.save_model("my_crfnet_model.pkl")
```

### Using the Command Line Interface

```bash
# Train with custom parameters
crfnet train \
    --input-dim 20 \
    --hidden-dim 128 \
    --output-dim 3 \
    --epochs 100 \
    --learning-rate 0.001 \
    --batch-size 64 \
    --samples 1000 \
    --output my_model.pkl

# Make predictions on new data
crfnet predict \
    --model my_model.pkl \
    --input "1.5,2.3,0.8,1.2,3.4,2.1,0.9,1.7,2.8,0.5,1.1,2.9,3.2,0.3,1.8,2.4,0.7,1.6,2.2,3.1"
```

### Processing Different Data Types

```python
from crfnet import CRFNet

model = CRFNet(input_dim=3, output_dim=2)

# Process numpy array
import numpy as np
data_array = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
results = model.process(data_array)

# Process list
data_list = [1.0, 2.0, 3.0]
results = model.process(data_list)

# Process dictionary
data_dict = {'feature1': 1.0, 'feature2': 2.0, 'feature3': 3.0}
results = model.process(data_dict)

print(results)
```

## Advanced Usage

### Custom Training Loop

```python
from crfnet import CRFNet
import numpy as np

model = CRFNet(input_dim=10, output_dim=5)

# Custom training with validation
X_train, y_train = create_sample_data(800, 10, 5)
X_val, y_val = create_sample_data(200, 10, 5, random_state=123)

best_val_acc = 0
for epoch in range(100):
    # Train on batch
    history = model.fit(X_train, y_train, epochs=1, verbose=False)
    
    # Validate
    val_predictions = model.predict(X_val)
    val_accuracy = np.mean(val_predictions == y_val)
    
    if val_accuracy > best_val_acc:
        best_val_acc = val_accuracy
        model.save_model(f"best_model_epoch_{epoch}.pkl")
    
    print(f"Epoch {epoch+1}: Val Acc = {val_accuracy:.4f}")
```

## Troubleshooting

### Common Issues

1. **Import Error**: Make sure CRFNet is properly installed with `pip install crfnet`

2. **Dimension Mismatch**: Ensure your input data has the correct number of features

3. **Memory Issues**: For large datasets, use smaller batch sizes

4. **Poor Performance**: Try adjusting learning rate, hidden dimension, or number of epochs

### Getting Help

- Check the GitHub repository: https://github.com/yourusername/crfnet
- Open an issue for bugs or feature requests
- Contact: your.email@example.com

## Contributing

We welcome contributions! Please see our GitHub repository for contribution guidelines.

## License

This project is licensed under the MIT License.
