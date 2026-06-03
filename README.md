# MNIST Handwritten Digit Classifier

A deep learning project built with PyTorch that trains a Multilayer Perceptron (MLP) neural network to recognize and classify handwritten digits (0-9) from the classic MNIST dataset. 

The trained model achieves an accuracy of approximately **97-98%** on unseen test images.

## Project Structure
- `mnist_digit_classifier.ipynb`: The main Jupyter Notebook containing data loading, model architecture, training loop, evaluation, and single-image testing.
- `.gitignore`: Configured to ignore large local dataset files (`data/`) and model weight outputs (`*.pth`).

## Model Architecture
The network consists of a fully connected neural network pipeline:
1. **Input Layer**: Flattens the 28x28 pixel images into a 784-dimensional vector.
2. **Hidden Layer 1**: Linear layer mapping 784 inputs to 128 features, followed by a ReLU activation.
3. **Hidden Layer 2**: Linear layer mapping 128 features to 64 features, followed by a ReLU activation.
4. **Output Layer**: Linear layer mapping 64 features to 10 class scores (representing digits 0-9).

## Requirements & Setup
Make sure you have Python and the required libraries installed:
```bash
pip install torch torchvision matplotlib