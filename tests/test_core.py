"""Tests for the core CRFNet functionality."""

import pytest
import numpy as np
from crfnet.core import CRFNet, create_sample_data


class TestCRFNet:
    """Test cases for the CRFNet class."""
    
    def test_initialization(self):
        """Test CRFNet initialization with default parameters."""
        model = CRFNet()
        assert model.input_dim == 10
        assert model.hidden_dim == 64
        assert model.output_dim == 5
        assert model.learning_rate == 0.01
        assert not model._is_trained
    
    def test_initialization_custom_params(self):
        """Test CRFNet initialization with custom parameters."""
        model = CRFNet(input_dim=20, hidden_dim=128, output_dim=10, learning_rate=0.001)
        assert model.input_dim == 20
        assert model.hidden_dim == 128
        assert model.output_dim == 10
        assert model.learning_rate == 0.001
    
    def test_forward_pass(self):
        """Test forward pass through the network."""
        model = CRFNet(input_dim=5, output_dim=3)
        X = np.random.randn(10, 5)
        
        output = model.forward(X)
        
        assert output.shape == (10, 3)
        # Check that output is a probability distribution
        assert np.allclose(np.sum(output, axis=1), 1.0)
        assert np.all(output >= 0)
        assert np.all(output <= 1)
    
    def test_forward_pass_wrong_input_dim(self):
        """Test forward pass with wrong input dimension."""
        model = CRFNet(input_dim=5, output_dim=3)
        X = np.random.randn(10, 3)  # Wrong input dimension
        
        with pytest.raises(ValueError, match="Expected input dimension 5, got 3"):
            model.forward(X)
    
    def test_fit_with_labels(self):
        """Test training with integer labels."""
        model = CRFNet(input_dim=5, output_dim=3, learning_rate=0.1)
        X = np.random.randn(50, 5)
        y = np.random.randint(0, 3, 50)
        
        history = model.fit(X, y, epochs=5, verbose=False)
        
        assert model._is_trained
        assert 'loss' in history
        assert 'accuracy' in history
        assert len(history['loss']) == 5
        assert len(history['accuracy']) == 5
        assert all(isinstance(loss, float) for loss in history['loss'])
        assert all(0 <= acc <= 1 for acc in history['accuracy'])
    
    def test_fit_with_onehot(self):
        """Test training with one-hot encoded labels."""
        model = CRFNet(input_dim=5, output_dim=3, learning_rate=0.1)
        X = np.random.randn(50, 5)
        y = np.eye(3)[np.random.randint(0, 3, 50)]  # One-hot encoded
        
        history = model.fit(X, y, epochs=5, verbose=False)
        
        assert model._is_trained
        assert len(history['loss']) == 5
        assert len(history['accuracy']) == 5
    
    def test_predict(self):
        """Test making predictions."""
        model = CRFNet(input_dim=5, output_dim=3)
        X = np.random.randn(10, 5)
        
        predictions = model.predict(X)
        
        assert predictions.shape == (10,)
        assert np.all(predictions >= 0)
        assert np.all(predictions < 3)
        assert predictions.dtype in [np.int32, np.int64]
    
    def test_predict_proba(self):
        """Test predicting probabilities."""
        model = CRFNet(input_dim=5, output_dim=3)
        X = np.random.randn(10, 5)
        
        probabilities = model.predict_proba(X)
        
        assert probabilities.shape == (10, 3)
        assert np.allclose(np.sum(probabilities, axis=1), 1.0)
        assert np.all(probabilities >= 0)
        assert np.all(probabilities <= 1)
    
    def test_process_numpy_array(self):
        """Test processing numpy array input."""
        model = CRFNet(input_dim=5, output_dim=3)
        data = np.random.randn(2, 5)
        
        results = model.process(data)
        
        assert 'predictions' in results
        assert 'probabilities' in results
        assert 'confidence' in results
        assert 'input_shape' in results
        assert 'model_info' in results
        
        assert len(results['predictions']) == 2
        assert len(results['probabilities']) == 2
        assert len(results['confidence']) == 2
        assert results['input_shape'] == (2, 5)
    
    def test_process_list_input(self):
        """Test processing list input."""
        model = CRFNet(input_dim=5, output_dim=3)
        data = [1.0, 2.0, 3.0, 4.0, 5.0]
        
        results = model.process(data)
        
        assert len(results['predictions']) == 1
        assert len(results['probabilities']) == 1
        assert len(results['confidence']) == 1
        assert results['input_shape'] == (1, 5)
    
    def test_process_dict_input(self):
        """Test processing dictionary input."""
        model = CRFNet(input_dim=3, output_dim=2)
        data = {'feature1': 1.0, 'feature2': 2.0, 'feature3': 3.0}
        
        results = model.process(data)
        
        assert len(results['predictions']) == 1
        assert len(results['probabilities']) == 1
        assert results['input_shape'] == (1, 3)
    
    def test_save_and_load_model(self, tmp_path):
        """Test saving and loading model."""
        # Create and train a model
        model1 = CRFNet(input_dim=5, output_dim=3, learning_rate=0.1)
        X = np.random.randn(20, 5)
        y = np.random.randint(0, 3, 20)
        model1.fit(X, y, epochs=3, verbose=False)
        
        # Save model
        model_path = tmp_path / "test_model.pkl"
        model1.save_model(str(model_path))
        
        # Load model
        model2 = CRFNet()
        model2.load_model(str(model_path))
        
        # Check that models are equivalent
        assert model2.input_dim == model1.input_dim
        assert model2.hidden_dim == model1.hidden_dim
        assert model2.output_dim == model1.output_dim
        assert model2.learning_rate == model1.learning_rate
        assert model2._is_trained == model1._is_trained
        
        # Check that predictions are the same
        test_data = np.random.randn(5, 5)
        pred1 = model1.predict(test_data)
        pred2 = model2.predict(test_data)
        np.testing.assert_array_equal(pred1, pred2)


class TestCreateSampleData:
    """Test cases for the create_sample_data function."""
    
    def test_default_parameters(self):
        """Test create_sample_data with default parameters."""
        X, y = create_sample_data()
        
        assert X.shape == (100, 10)
        assert y.shape == (100,)
        assert np.all(y >= 0)
        assert np.all(y < 5)
    
    def test_custom_parameters(self):
        """Test create_sample_data with custom parameters."""
        X, y = create_sample_data(n_samples=50, input_dim=8, n_classes=3)
        
        assert X.shape == (50, 8)
        assert y.shape == (50,)
        assert np.all(y >= 0)
        assert np.all(y < 3)
    
    def test_reproducibility(self):
        """Test that the same random state produces the same data."""
        X1, y1 = create_sample_data(random_state=42)
        X2, y2 = create_sample_data(random_state=42)
        
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)
    
    def test_different_random_states(self):
        """Test that different random states produce different data."""
        X1, y1 = create_sample_data(random_state=42)
        X2, y2 = create_sample_data(random_state=123)
        
        assert not np.array_equal(X1, X2)
        # Note: y might be the same by chance, so we don't test that


@pytest.fixture
def trained_model():
    """Fixture providing a trained CRFNet model."""
    model = CRFNet(input_dim=5, output_dim=3, learning_rate=0.1)
    X, y = create_sample_data(n_samples=50, input_dim=5, n_classes=3)
    model.fit(X, y, epochs=5, verbose=False)
    return model


class TestTrainedModel:
    """Test cases using a trained model."""
    
    def test_trained_model_predictions(self, trained_model):
        """Test that trained model makes reasonable predictions."""
        X_test, y_test = create_sample_data(n_samples=10, input_dim=5, n_classes=3, random_state=999)
        
        predictions = trained_model.predict(X_test)
        probabilities = trained_model.predict_proba(X_test)
        
        assert len(predictions) == 10
        assert probabilities.shape == (10, 3)
        assert trained_model._is_trained
    
    def test_model_confidence(self, trained_model):
        """Test that model confidence scores are reasonable."""
        X_test = np.random.randn(5, 5)
        results = trained_model.process(X_test)
        
        confidences = results['confidence']
        assert all(0 <= conf <= 1 for conf in confidences)
        assert len(confidences) == 5
