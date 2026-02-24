"""
Radar Threat Classification System - Training Script
=====================================================
Main execution script that:
1. Generates synthetic radar data
2. Builds the CNN-LSTM model
3. Trains and evaluates the model
4. Visualizes results (Accuracy curves, Confusion Matrix)
5. Saves the trained model

Author: Radar ML Team
Project: SAM Engagement Threat Classification
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for Docker/CI
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# Suppress TensorFlow warnings for cleaner output
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf

# Import our custom modules
from radar_data import RadarGenerator
from radar_model import get_model, print_model_info


# ============================================
# CONFIGURATION
# ============================================

CONFIG = {
    'num_samples': 5000,          # Total samples to generate
    'time_steps': 1000,           # Length of each signal
    'epochs': 10,                 # Training epochs
    'batch_size': 32,             # Batch size for training
    'validation_split': 0.15,     # Validation data from training set
    'test_size': 0.2,             # Test set size
    'learning_rate': 0.001,       # Adam learning rate
    'model_save_path': 'radar_system.h5',
    'random_seed': 42
}

# Class names for visualization
CLASS_NAMES = ['Bird\n(Non-Threat)', 'Drone\n(Non-Threat)', 
               'Missile\n(Threat)', 'Jamming\n(Interference)']
CLASS_NAMES_SHORT = ['Bird', 'Drone', 'Missile', 'Jamming']


def print_header():
    """Print project header."""
    print()
    print("=" * 65)
    print("   RADAR THREAT CLASSIFICATION SYSTEM")
    print("   CNN-LSTM Deep Learning Model")
    print("=" * 65)
    print()
    print("   Problem: Classify radar echoes as Threat/Non-Threat/Jamming")
    print("   Solution: Hybrid CNN-LSTM on synthetic Doppler signatures")
    print()
    print("=" * 65)
    print()


def plot_sample_signals(generator, save_path='sample_signals.png'):
    """
    Plot example signals from each class for visualization.
    
    Args:
        generator: RadarGenerator instance
        save_path: Path to save the figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle('Sample Radar Signatures by Target Class', fontsize=14, fontweight='bold')
    
    titles = [
        'Class 0: Bird (Low freq + amplitude modulation)',
        'Class 1: Drone (High freq rotor signature)',
        'Class 2: Missile (Linear chirp - acceleration)',
        'Class 3: Jamming (Gaussian noise)'
    ]
    
    colors = ['#2ecc71', '#3498db', '#e74c3c', '#9b59b6']
    
    for idx, ax in enumerate(axes.flat):
        signal = generator.generate_sample(idx)
        time = np.linspace(0, 1, len(signal))
        
        ax.plot(time, signal, color=colors[idx], linewidth=0.5, alpha=0.8)
        ax.set_title(titles[idx], fontsize=11)
        ax.set_xlabel('Time (seconds)')
        ax.set_ylabel('Amplitude (normalized)')
        ax.set_ylim(-1.2, 1.2)
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Sample signals saved to: {save_path}")


def plot_training_history(history, save_path='training_history.png'):
    """
    Plot training and validation accuracy/loss curves.
    
    Args:
        history: Keras training history object
        save_path: Path to save the figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(history.history['accuracy']) + 1)
    
    # Accuracy Plot
    ax1 = axes[0]
    ax1.plot(epochs, history.history['accuracy'], 'b-o', 
             label='Training Accuracy', linewidth=2, markersize=6)
    ax1.plot(epochs, history.history['val_accuracy'], 'r-s', 
             label='Validation Accuracy', linewidth=2, markersize=6)
    ax1.set_title('Model Accuracy vs Epoch', fontsize=13, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Accuracy', fontsize=11)
    ax1.set_ylim(0, 1.05)
    ax1.legend(loc='lower right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(epochs)
    
    # Add accuracy annotations
    final_train_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    ax1.annotate(f'{final_train_acc:.2%}', 
                 xy=(epochs[-1], final_train_acc),
                 xytext=(5, 5), textcoords='offset points', fontsize=9)
    ax1.annotate(f'{final_val_acc:.2%}', 
                 xy=(epochs[-1], final_val_acc),
                 xytext=(5, -10), textcoords='offset points', fontsize=9)
    
    # Loss Plot
    ax2 = axes[1]
    ax2.plot(epochs, history.history['loss'], 'b-o', 
             label='Training Loss', linewidth=2, markersize=6)
    ax2.plot(epochs, history.history['val_loss'], 'r-s', 
             label='Validation Loss', linewidth=2, markersize=6)
    ax2.set_title('Model Loss vs Epoch', fontsize=13, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('Loss', fontsize=11)
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(epochs)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Training history saved to: {save_path}")


def plot_confusion_matrix(y_true, y_pred, save_path='confusion_matrix.png'):
    """
    Plot confusion matrix heatmap.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        save_path: Path to save the figure
    """
    cm = confusion_matrix(y_true, y_pred)
    
    # Calculate percentages
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create heatmap
    sns.heatmap(cm, annot=False, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                ax=ax, cbar_kws={'label': 'Count'})
    
    # Add annotations with count and percentage
    for i in range(len(cm)):
        for j in range(len(cm)):
            count = cm[i, j]
            percent = cm_percent[i, j]
            text_color = 'white' if count > cm.max() / 2 else 'black'
            ax.text(j + 0.5, i + 0.5, f'{count}\n({percent:.1f}%)',
                    ha='center', va='center', color=text_color, fontsize=11)
    
    ax.set_title('Confusion Matrix - Radar Threat Classification', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Predicted Class', fontsize=12)
    ax.set_ylabel('True Class', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to: {save_path}")
    
    return cm


def main():
    """Main execution function."""
    
    print_header()
    
    # ========================================
    # STEP 1: Generate Synthetic Data
    # ========================================
    print("STEP 1: GENERATING SYNTHETIC RADAR DATA")
    print("-" * 45)
    
    generator = RadarGenerator(
        num_samples=CONFIG['num_samples'],
        time_steps=CONFIG['time_steps'],
        random_seed=CONFIG['random_seed']
    )
    
    X_train, X_test, y_train, y_test = generator.generate_dataset(
        test_size=CONFIG['test_size']
    )
    
    print()
    
    # Plot sample signals
    print("Plotting sample signals from each class...")
    plot_sample_signals(generator)
    print()
    
    # ========================================
    # STEP 2: Build Model
    # ========================================
    print("STEP 2: BUILDING CNN-LSTM MODEL")
    print("-" * 45)
    
    print_model_info()
    print()
    
    model = get_model(
        input_shape=(CONFIG['time_steps'], 1),
        num_classes=4,
        learning_rate=CONFIG['learning_rate']
    )
    
    print("\nKeras Model Summary:")
    model.summary()
    print()
    
    # ========================================
    # STEP 3: Train Model
    # ========================================
    print("STEP 3: TRAINING MODEL")
    print("-" * 45)
    print(f"  Epochs: {CONFIG['epochs']}")
    print(f"  Batch Size: {CONFIG['batch_size']}")
    print(f"  Validation Split: {CONFIG['validation_split']:.0%}")
    print()
    
    # Add early stopping for better training
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=0.0001,
            verbose=1
        )
    ]
    
    history = model.fit(
        X_train, y_train,
        epochs=CONFIG['epochs'],
        batch_size=CONFIG['batch_size'],
        validation_split=CONFIG['validation_split'],
        callbacks=callbacks,
        verbose=1
    )
    
    print()
    
    # ========================================
    # STEP 4: Evaluate Model
    # ========================================
    print("STEP 4: EVALUATING MODEL")
    print("-" * 45)
    
    # Evaluate on test set
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n  Test Loss: {test_loss:.4f}")
    print(f"  Test Accuracy: {test_accuracy:.2%}")
    
    # Get predictions
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Print classification report
    print("\n  Classification Report:")
    print("-" * 45)
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES_SHORT))
    
    # ========================================
    # STEP 5: Visualize Results
    # ========================================
    print("STEP 5: VISUALIZING RESULTS")
    print("-" * 45)
    
    # Plot training history
    print("\nPlotting training history...")
    plot_training_history(history)
    
    # Plot confusion matrix
    print("\nPlotting confusion matrix...")
    cm = plot_confusion_matrix(y_test, y_pred)
    
    # ========================================
    # STEP 6: Save Model
    # ========================================
    print("\nSTEP 6: SAVING MODEL")
    print("-" * 45)
    
    model.save(CONFIG['model_save_path'])
    print(f"  Model saved to: {CONFIG['model_save_path']}")
    
    # Also save in newer format
    model.save('radar_system.keras')
    print(f"  Model also saved to: radar_system.keras")
    
    # ========================================
    # SUMMARY
    # ========================================
    print()
    print("=" * 65)
    print("   TRAINING COMPLETE!")
    print("=" * 65)
    print()
    print(f"   Final Test Accuracy: {test_accuracy:.2%}")
    print(f"   Model saved as: {CONFIG['model_save_path']}")
    print()
    print("   Generated Files:")
    print("   - sample_signals.png (Example radar signatures)")
    print("   - training_history.png (Accuracy/Loss curves)")
    print("   - confusion_matrix.png (Classification results)")
    print("   - radar_system.h5 (Trained model - legacy format)")
    print("   - radar_system.keras (Trained model - new format)")
    print()
    print("=" * 65)
    
    return model, history


if __name__ == "__main__":
    model, history = main()
