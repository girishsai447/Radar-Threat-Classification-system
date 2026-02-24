import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import io

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from radar_data import RadarGenerator
from radar_model import get_model, get_model_summary

# --- App Configuration ---
st.set_page_config(
    page_title="Radar Threat Classifier",
    page_icon="📡",
    layout="wide"
)

st.title("📡 Radar Threat Classification System")
st.markdown("""
A **CNN-LSTM deep learning** system for classifying radar Doppler echoes as **Threat**, **Non-Threat**, or **Jamming** signals.  
Choose a mode from the sidebar to explore radar signatures or classify signals in real-time.
""")

# --- Constants ---
CLASS_NAMES = ['Bird', 'Drone', 'Missile', 'Jamming']
CLASS_CATEGORIES = ['Non-Threat', 'Non-Threat', 'Threat', 'Interference']
CLASS_COLORS = ['#2ecc71', '#3498db', '#e74c3c', '#9b59b6']
CLASS_EMOJIS = ['🐦', '🤖', '🚀', '📶']

# --- About Section ---
with st.expander("About This System"):
    st.markdown("""
    This system uses a hybrid **CNN-LSTM neural network** to classify radar echo signatures into 4 categories:
    
    | Class | Target | Category | Physics |
    |-------|--------|----------|---------|
    | 0 | Bird | Non-Threat | Low freq sine + amplitude modulation (wing flapping) |
    | 1 | Drone | Non-Threat | High freq rotor signature + harmonics |
    | 2 | Missile | Threat | Linear chirp signal (accelerating target) |
    | 3 | Jamming | Interference | Gaussian white noise |
    
    **Architecture:** Conv1D(64) → BatchNorm → MaxPool → Conv1D(64) → BatchNorm → MaxPool → LSTM(64) → Dense(32) → Dense(4, softmax)
    """)


# --- Model Loading ---
@st.cache_resource
def load_trained_model():
    """Load the trained CNN-LSTM model."""
    model_paths = ['radar_system.keras', 'radar_system.h5']
    for path in model_paths:
        if os.path.exists(path):
            model = tf.keras.models.load_model(path)
            return model
    return None


# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Control Panel")
    mode = st.radio(
        "Choose Mode",
        ("🔍 Explore Radar Signals", "🎯 Classify Signal", "🧠 Train New Model", "📊 Model Architecture")
    )
    
    st.markdown("---")
    st.markdown("### Signal Parameters")
    time_steps = st.selectbox("Signal Length (time steps)", [500, 1000, 2000], index=1)
    sample_rate = st.slider("Sample Rate (Hz)", 500, 2000, 1000)


# --- Mode 1: Explore Radar Signals ---
if mode == "🔍 Explore Radar Signals":
    st.subheader("🔍 Explore Synthetic Radar Signatures")
    st.markdown("Visualize what each target class looks like as a radar Doppler signature.")
    
    generator = RadarGenerator(num_samples=100, time_steps=time_steps, sample_rate=sample_rate)
    
    # Generate and plot all 4 classes
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle('Radar Doppler Signatures by Target Class', fontsize=14, fontweight='bold')
    
    titles = [
        f'{CLASS_EMOJIS[0]} Bird (Low freq + wing flapping)',
        f'{CLASS_EMOJIS[1]} Drone (High freq rotor signature)',
        f'{CLASS_EMOJIS[2]} Missile (Linear chirp - acceleration)',
        f'{CLASS_EMOJIS[3]} Jamming (Gaussian noise)'
    ]
    
    for idx, ax in enumerate(axes.flat):
        signal = generator.generate_sample(idx)
        time_axis = np.linspace(0, time_steps / sample_rate, time_steps)
        ax.plot(time_axis, signal, color=CLASS_COLORS[idx], linewidth=0.5, alpha=0.8)
        ax.set_title(titles[idx], fontsize=11)
        ax.set_xlabel('Time (seconds)')
        ax.set_ylabel('Amplitude')
        ax.set_ylim(-1.2, 1.2)
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # Interactive single-class explorer
    st.markdown("---")
    st.subheader("Interactive Signal Explorer")
    
    col1, col2 = st.columns([1, 3])
    with col1:
        selected_class = st.selectbox("Select Target", CLASS_NAMES)
        num_signals = st.slider("Overlay signals", 1, 10, 3)
        if st.button("🔄 Regenerate"):
            st.rerun()
    
    with col2:
        class_id = CLASS_NAMES.index(selected_class)
        fig2, ax2 = plt.subplots(figsize=(12, 4))
        
        for i in range(num_signals):
            signal = generator.generate_sample(class_id)
            time_axis = np.linspace(0, time_steps / sample_rate, time_steps)
            ax2.plot(time_axis, signal, alpha=0.6, linewidth=0.8, label=f'Sample {i+1}')
        
        ax2.set_title(f'{CLASS_EMOJIS[class_id]} {selected_class} - {CLASS_CATEGORIES[class_id]}', fontsize=13)
        ax2.set_xlabel('Time (seconds)')
        ax2.set_ylabel('Amplitude')
        ax2.legend(loc='upper right')
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig2)


# --- Mode 2: Classify Signal ---
elif mode == "🎯 Classify Signal":
    st.subheader("🎯 Real-Time Signal Classification")
    
    model = load_trained_model()
    
    if model is None:
        st.warning("⚠️ No trained model found! Please train the model first using the '🧠 Train New Model' mode or by running `python train.py`.")
        st.info("Expected model files: `radar_system.keras` or `radar_system.h5`")
    else:
        st.success("✅ Model loaded successfully!")
        
        st.markdown("Generate a random radar signal and classify it in real-time.")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            signal_type = st.selectbox(
                "Generate signal type (for testing):",
                ["Random (Unknown)", "Bird", "Drone", "Missile", "Jamming"]
            )
            
            if st.button("📡 Generate & Classify", type="primary"):
                generator = RadarGenerator(num_samples=10, time_steps=1000, 
                                          sample_rate=1000, random_seed=np.random.randint(0, 10000))
                
                if signal_type == "Random (Unknown)":
                    true_class = np.random.randint(0, 4)
                else:
                    true_class = CLASS_NAMES.index(signal_type)
                
                signal = generator.generate_sample(true_class)
                
                # Classify
                signal_input = signal.reshape(1, -1, 1)
                predictions = model.predict(signal_input, verbose=0)[0]
                predicted_class = np.argmax(predictions)
                confidence = predictions[predicted_class] * 100
                
                # Store in session state
                st.session_state['signal'] = signal
                st.session_state['true_class'] = true_class
                st.session_state['predicted_class'] = predicted_class
                st.session_state['predictions'] = predictions
                st.session_state['confidence'] = confidence
        
        # Display results if available
        if 'signal' in st.session_state:
            signal = st.session_state['signal']
            true_class = st.session_state['true_class']
            predicted_class = st.session_state['predicted_class']
            predictions = st.session_state['predictions']
            confidence = st.session_state['confidence']
            
            with col2:
                # Result card
                is_correct = true_class == predicted_class
                threat_level = CLASS_CATEGORIES[predicted_class]
                
                if threat_level == 'Threat':
                    st.error(f"🚨 **THREAT DETECTED: {CLASS_NAMES[predicted_class]}**")
                elif threat_level == 'Interference':
                    st.warning(f"📶 **JAMMING DETECTED**")
                else:
                    st.success(f"✅ **NON-THREAT: {CLASS_NAMES[predicted_class]}**")
                
                st.metric("Confidence", f"{confidence:.1f}%")
                st.metric("True Label", f"{CLASS_NAMES[true_class]} ({CLASS_CATEGORIES[true_class]})")
                
                if is_correct:
                    st.success("✓ Correct classification!")
                else:
                    st.error(f"✗ Misclassified (True: {CLASS_NAMES[true_class]})")
            
            # Signal plot
            fig3, ax3 = plt.subplots(figsize=(12, 4))
            time_axis = np.linspace(0, 1, len(signal))
            ax3.plot(time_axis, signal, color=CLASS_COLORS[predicted_class], linewidth=0.6)
            ax3.set_title(f'Classified as: {CLASS_NAMES[predicted_class]} ({confidence:.1f}% confidence)', fontweight='bold')
            ax3.set_xlabel('Time (seconds)')
            ax3.set_ylabel('Amplitude')
            ax3.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig3)
            
            # Probability bar chart
            st.markdown("#### Class Probabilities")
            fig4, ax4 = plt.subplots(figsize=(8, 3))
            bars = ax4.barh(CLASS_NAMES, predictions * 100, color=CLASS_COLORS)
            ax4.set_xlabel('Probability (%)')
            ax4.set_xlim(0, 105)
            for bar, prob in zip(bars, predictions):
                ax4.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                        f'{prob*100:.1f}%', va='center', fontsize=10)
            plt.tight_layout()
            st.pyplot(fig4)


# --- Mode 3: Train New Model ---
elif mode == "🧠 Train New Model":
    st.subheader("🧠 Train CNN-LSTM Model")
    st.markdown("Configure and train the radar threat classifier directly from this dashboard.")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        num_samples = st.number_input("Total Samples", value=2000, min_value=200, max_value=20000, step=500)
        epochs = st.number_input("Epochs", value=10, min_value=1, max_value=100)
    with col2:
        batch_size = st.selectbox("Batch Size", [16, 32, 64, 128], index=1)
        learning_rate = st.select_slider("Learning Rate", [0.0001, 0.0005, 0.001, 0.005, 0.01], value=0.001)
    with col3:
        val_split = st.slider("Validation Split", 0.05, 0.30, 0.15)
        test_size = st.slider("Test Split", 0.10, 0.30, 0.20)
    
    if st.button("🚀 Start Training", type="primary"):
        
        # Step 1: Generate Data
        with st.spinner("Generating synthetic radar data..."):
            progress = st.progress(0, text="Generating radar signals...")
            generator = RadarGenerator(num_samples=num_samples, time_steps=1000, random_seed=42)
            X_train, X_test, y_train, y_test = generator.generate_dataset(test_size=test_size)
            progress.progress(20, text="Data generated!")
        
        st.success(f"✅ Generated {num_samples} samples | Train: {len(X_train)} | Test: {len(X_test)}")
        
        # Step 2: Build Model
        with st.spinner("Building CNN-LSTM model..."):
            model = get_model(input_shape=(1000, 1), num_classes=4, learning_rate=learning_rate)
            progress.progress(30, text="Model built!")
        
        # Step 3: Train
        st.markdown("#### Training Progress")
        training_placeholder = st.empty()
        metrics_placeholder = st.empty()
        
        class StreamlitCallback(tf.keras.callbacks.Callback):
            def __init__(self):
                self.epoch_data = {'accuracy': [], 'val_accuracy': [], 'loss': [], 'val_loss': []}
            
            def on_epoch_end(self, epoch, logs=None):
                self.epoch_data['accuracy'].append(logs['accuracy'])
                self.epoch_data['val_accuracy'].append(logs['val_accuracy'])
                self.epoch_data['loss'].append(logs['loss'])
                self.epoch_data['val_loss'].append(logs['val_loss'])
                
                progress.progress(
                    30 + int(60 * (epoch + 1) / epochs),
                    text=f"Epoch {epoch+1}/{epochs} - Acc: {logs['accuracy']:.4f} - Val Acc: {logs['val_accuracy']:.4f}"
                )
        
        st_callback = StreamlitCallback()
        
        with st.spinner("Training in progress..."):
            history = model.fit(
                X_train, y_train,
                epochs=epochs,
                batch_size=batch_size,
                validation_split=val_split,
                callbacks=[
                    st_callback,
                    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
                    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=0.0001)
                ],
                verbose=0
            )
        
        progress.progress(90, text="Evaluating model...")
        
        # Step 4: Evaluate
        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
        y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
        
        progress.progress(100, text="Training complete!")
        
        # Display metrics
        st.markdown("#### Results")
        mcol1, mcol2, mcol3, mcol4 = st.columns(4)
        mcol1.metric("Test Accuracy", f"{test_acc:.2%}")
        mcol2.metric("Test Loss", f"{test_loss:.4f}")
        mcol3.metric("Epochs Trained", len(history.history['accuracy']))
        mcol4.metric("Parameters", f"{model.count_params():,}")
        
        # Training curves
        st.markdown("#### Training Curves")
        fig5, axes5 = plt.subplots(1, 2, figsize=(14, 5))
        epoch_range = range(1, len(history.history['accuracy']) + 1)
        
        axes5[0].plot(epoch_range, history.history['accuracy'], 'b-o', label='Train', linewidth=2, markersize=5)
        axes5[0].plot(epoch_range, history.history['val_accuracy'], 'r-s', label='Validation', linewidth=2, markersize=5)
        axes5[0].set_title('Accuracy', fontweight='bold')
        axes5[0].set_xlabel('Epoch')
        axes5[0].legend()
        axes5[0].grid(True, alpha=0.3)
        
        axes5[1].plot(epoch_range, history.history['loss'], 'b-o', label='Train', linewidth=2, markersize=5)
        axes5[1].plot(epoch_range, history.history['val_loss'], 'r-s', label='Validation', linewidth=2, markersize=5)
        axes5[1].set_title('Loss', fontweight='bold')
        axes5[1].set_xlabel('Epoch')
        axes5[1].legend()
        axes5[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig5)
        
        # Confusion Matrix
        st.markdown("#### Confusion Matrix")
        from sklearn.metrics import confusion_matrix, classification_report
        cm = confusion_matrix(y_test, y_pred)
        
        fig6, ax6 = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax6)
        ax6.set_title('Confusion Matrix', fontweight='bold')
        ax6.set_xlabel('Predicted')
        ax6.set_ylabel('True')
        plt.tight_layout()
        st.pyplot(fig6)
        
        # Classification Report
        st.markdown("#### Classification Report")
        report = classification_report(y_test, y_pred, target_names=CLASS_NAMES)
        st.code(report)
        
        # Save Model
        model.save('radar_system.keras')
        model.save('radar_system.h5')
        st.success("✅ Model saved as `radar_system.keras` and `radar_system.h5`")


# --- Mode 4: Model Architecture ---
elif mode == "📊 Model Architecture":
    st.subheader("📊 CNN-LSTM Model Architecture")
    
    st.markdown("""
    ```
    Input (1000, 1)  ←  1D Radar Time-Series Signal
        │
        ▼
    ┌─────────────────────────────────┐
    │   CNN BLOCK (Feature Extraction)│
    │                                 │
    │   Conv1D(64, k=5) + ReLU       │ ← Detect local signal patterns
    │   BatchNormalization            │
    │   MaxPooling1D(2)               │ ← Downsample: 1000 → 500
    │                                 │
    │   Conv1D(64, k=5) + ReLU       │ ← Deeper pattern detection
    │   BatchNormalization            │
    │   MaxPooling1D(2)               │ ← Downsample: 500 → 250
    │                                 │
    │   Dropout(0.3)                  │ ← Regularization
    └─────────────────────────────────┘
        │
        ▼
    ┌─────────────────────────────────┐
    │   LSTM BLOCK (Temporal Learning)│
    │                                 │
    │   LSTM(64 units)                │ ← Learn motion/acceleration
    │   dropout=0.2                   │   patterns over time
    │   recurrent_dropout=0.2         │
    └─────────────────────────────────┘
        │
        ▼
    ┌─────────────────────────────────┐
    │   CLASSIFICATION HEAD           │
    │                                 │
    │   Dense(32) + ReLU + L2(0.001)  │
    │   Dropout(0.3)                  │
    │   Dense(4) + Softmax            │ ← Output probabilities
    └─────────────────────────────────┘
        │
        ▼
    Output: [Bird, Drone, Missile, Jamming]
    ```
    """)
    
    # Build and display model summary
    st.markdown("#### Keras Model Summary")
    model = get_model()
    summary = get_model_summary(model)
    st.code(summary)
    
    st.metric("Total Parameters", f"{model.count_params():,}")
    
    # Training configuration info
    st.markdown("#### Default Training Configuration")
    config_data = {
        "Parameter": ["Samples", "Time Steps", "Epochs", "Batch Size", "Learning Rate", 
                      "Validation Split", "Optimizer", "Loss Function"],
        "Value": ["5,000", "1,000", "10", "32", "0.001", 
                  "15%", "Adam", "Sparse Categorical Crossentropy"]
    }
    st.table(config_data)

else:
    st.info("Select a mode from the sidebar to get started.")
