import numpy as np

class SimpleNeuralNetwork:
    """
    Simple Neural Network with one hidden layer
    """
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.1):
        """
        Initialize the neural network
        
        Args:
            input_size: Number of input features
            hidden_size: Number of neurons in hidden layer
            output_size: Number of output neurons
            learning_rate: Learning rate for gradient descent
        """
        self.learning_rate = learning_rate
        
        # Initialize weights with random values
        self.W1 = np.random.randn(input_size, hidden_size) * 0.5
        self.b1 = np.zeros((1, hidden_size))
        
        self.W2 = np.random.randn(hidden_size, output_size) * 0.5
        self.b2 = np.zeros((1, output_size))
    
    def sigmoid(self, x):
        """Sigmoid activation function"""
        return 1 / (1 + np.exp(-np.clip(x, -250, 250)))
    
    def sigmoid_derivative(self, x):
        """Derivative of sigmoid function"""
        s = self.sigmoid(x)
        return s * (1 - s)
    
    def forward(self, X):
        """
        Forward propagation
        
        Args:
            X: Input data (m samples, n features)
        
        Returns:
            output: Network output
        """
        # Hidden layer
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.sigmoid(self.z1)
        
        # Output layer
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.sigmoid(self.z2)
        
        return self.a2
    
    def backward(self, X, y, output):
        """
        Backward propagation
        
        Args:
            X: Input data
            y: True labels
            output: Predicted output
        """
        m = X.shape[0]  # Number of samples
        
        # Calculate gradients
        dz2 = output - y
        dW2 = (1/m) * np.dot(self.a1.T, dz2)
        db2 = (1/m) * np.sum(dz2, axis=0, keepdims=True)
        
        da1 = np.dot(dz2, self.W2.T)
        dz1 = da1 * self.sigmoid_derivative(self.z1)
        dW1 = (1/m) * np.dot(X.T, dz1)
        db1 = (1/m) * np.sum(dz1, axis=0, keepdims=True)
        
        # Update weights
        self.W2 -= self.learning_rate * dW2
        self.b2 -= self.learning_rate * db2
        self.W1 -= self.learning_rate * dW1
        self.b1 -= self.learning_rate * db1
    
    def train(self, X, y, epochs=1000, verbose=True):
        """
        Train the neural network
        
        Args:
            X: Training data
            y: Training labels
            epochs: Number of training iterations
            verbose: Print loss every 100 epochs
        """
        for i in range(epochs):
            # Forward propagation
            output = self.forward(X)
            
            # Calculate loss (Mean Squared Error)
            loss = np.mean((output - y) ** 2)
            
            # Backward propagation
            self.backward(X, y, output)
            
            # Print loss
            if verbose and i % 100 == 0:
                print(f"Epoch {i}, Loss: {loss:.4f}")
    
    def predict(self, X):
        """
        Make predictions
        
        Args:
            X: Input data
        
        Returns:
            predictions: Predicted outputs
        """
        output = self.forward(X)
        return output
    
    def accuracy(self, X, y, threshold=0.5):
        """
        Calculate accuracy for binary classification
        
        Args:
            X: Input data
            y: True labels
            threshold: Classification threshold
        
        Returns:
            accuracy: Accuracy percentage
        """
        predictions = self.predict(X)
        predictions = (predictions > threshold).astype(int)
        accuracy = np.mean(predictions == y) * 100
        return accuracy


# Example usage
if __name__ == "__main__":
    # Create sample data (XOR problem)
    X = np.array([[0, 0],
                  [0, 1],
                  [1, 0],
                  [1, 1]])
    
    y = np.array([[0],
                  [1],
                  [1],
                  [0]])
    
    # Create and train the network
    print("Creating Neural Network...")
    nn = SimpleNeuralNetwork(input_size=2, hidden_size=4, output_size=1, learning_rate=0.5)
    
    print("\nTraining...")
    nn.train(X, y, epochs=2000, verbose=True)
    
    print("\nPredictions:")
    predictions = nn.predict(X)
    for i in range(len(X)):
        print(f"Input: {X[i]}, Expected: {y[i][0]}, Predicted: {predictions[i][0]:.4f}")
    
    print(f"\nAccuracy: {nn.accuracy(X, y):.2f}%")