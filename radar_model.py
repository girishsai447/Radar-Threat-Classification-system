"""
Radar Model Architecture Module
================================
Defines the CNN-LSTM hybrid neural network for radar signal classification.

Architecture Overview:
    Input (1000, 1) -> CNN Block -> LSTM Block -> Dense Output (4 classes)
    
The CNN layers extract local signal features (patterns, shapes).
The LSTM layer captures temporal dependencies (motion, acceleration).
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, LSTM, Dense, 
    Dropout, BatchNormalization, Input
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2


def get_model(input_shape: tuple = (1000, 1), 
              num_classes: int = 4,
              learning_rate: float = 0.001) -> tf.keras.Model:
    """
    Build and compile the CNN-LSTM hybrid model for radar classification.
    
    Architecture:
        - 2x Conv1D blocks for feature extraction (signal shape detection)
        - 1x LSTM layer for sequence/temporal pattern learning
        - Dense layers for classification
    
    Args:
        input_shape: Shape of input signal (time_steps, features)
        num_classes: Number of output classes
        learning_rate: Learning rate for Adam optimizer
        
    Returns:
        Compiled Keras model ready for training
    """
    
    model = Sequential(name='RadarThreatClassifier')
    
    # ========================
    # CNN BLOCK - Feature Extraction
    # ========================
    # Purpose: Extract local patterns from radar signals
    # (e.g., frequency content, amplitude variations, chirp shapes)
    
    # First Conv1D Layer
    model.add(Input(shape=input_shape))
    model.add(Conv1D(
        filters=64,
        kernel_size=5,
        activation='relu',
        padding='same',
        kernel_regularizer=l2(0.001),
        name='conv1d_1'
    ))
    model.add(BatchNormalization(name='bn_1'))
    model.add(MaxPooling1D(pool_size=2, name='maxpool_1'))
    
    # Second Conv1D Layer
    model.add(Conv1D(
        filters=64,
        kernel_size=5,
        activation='relu',
        padding='same',
        kernel_regularizer=l2(0.001),
        name='conv1d_2'
    ))
    model.add(BatchNormalization(name='bn_2'))
    model.add(MaxPooling1D(pool_size=2, name='maxpool_2'))
    
    # Dropout for regularization
    model.add(Dropout(0.3, name='dropout_cnn'))
    
    # ========================
    # LSTM BLOCK - Temporal Learning
    # ========================
    # Purpose: Learn sequential dependencies in the signal
    # (e.g., acceleration patterns, periodic motions, frequency evolution)
    
    model.add(LSTM(
        units=64,
        return_sequences=False,  # Only final output for classification
        dropout=0.2,
        recurrent_dropout=0.2,
        name='lstm_layer'
    ))
    
    # ========================
    # CLASSIFICATION HEAD
    # ========================
    
    # Intermediate dense layer
    model.add(Dense(
        units=32,
        activation='relu',
        kernel_regularizer=l2(0.001),
        name='dense_hidden'
    ))
    model.add(Dropout(0.3, name='dropout_dense'))
    
    # Output layer with softmax for multi-class classification
    model.add(Dense(
        units=num_classes,
        activation='softmax',
        name='output'
    ))
    
    # ========================
    # COMPILE MODEL
    # ========================
    
    optimizer = Adam(learning_rate=learning_rate)
    
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def get_model_summary(model: tf.keras.Model) -> str:
    """
    Get a formatted string summary of the model architecture.
    
    Args:
        model: Keras model
        
    Returns:
        String containing model summary
    """
    summary_lines = []
    model.summary(print_fn=lambda x: summary_lines.append(x))
    return '\n'.join(summary_lines)


def print_model_info():
    """Print detailed information about the model architecture."""
    
    print("=" * 60)
    print("RADAR THREAT CLASSIFIER - CNN-LSTM ARCHITECTURE")
    print("=" * 60)
    print()
    print("INPUT: 1D Radar Signal (1000 time steps)")
    print()
    print("LAYER BREAKDOWN:")
    print("-" * 40)
    print()
    print("1. CNN BLOCK (Feature Extraction)")
    print("   - Conv1D (64 filters, kernel=5) + ReLU")
    print("   - BatchNorm + MaxPool(2)")
    print("   - Conv1D (64 filters, kernel=5) + ReLU")
    print("   - BatchNorm + MaxPool(2)")
    print("   - Dropout(0.3)")
    print()
    print("2. LSTM BLOCK (Temporal Learning)")
    print("   - LSTM (64 units)")
    print("   - Captures sequence patterns")
    print()
    print("3. CLASSIFICATION HEAD")
    print("   - Dense(32) + ReLU")
    print("   - Dropout(0.3)")
    print("   - Dense(4) + Softmax")
    print()
    print("OUTPUT: 4 Classes")
    print("   [Bird, Drone, Missile, Jamming]")
    print("=" * 60)


# Test model creation when run directly
if __name__ == "__main__":
    print("Building model...")
    model = get_model()
    
    print_model_info()
    print()
    print("KERAS MODEL SUMMARY:")
    print("-" * 40)
    model.summary()
    
    print(f"\nTotal parameters: {model.count_params():,}")
