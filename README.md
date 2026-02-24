# 📡 Radar Threat Classification System

A deep learning system for classifying radar echoes using a hybrid **CNN-LSTM** architecture. This project simulates radar Doppler signatures and trains a neural network to distinguish between threats, non-threats, and jamming signals. Includes a **Streamlit dashboard** for interactive signal exploration, real-time classification, and model training.

---

## Problem Statement

Develop a CNN-LSTM model to classify radar echoes as:

- **Threat** (e.g., high-speed missiles, aircraft)
- **Non-Threat** (e.g., birds, drones, clutter)
- **Jamming/Interference** (electronic warfare signals)

---

## Target Classes

| Class | Target Type | Category     | Physics Simulation                                   |
| ----- | ----------- | ------------ | ---------------------------------------------------- |
| 0     | Bird        | Non-Threat   | Low freq sine + amplitude modulation (wing flapping) |
| 1     | Drone       | Non-Threat   | High freq rotor signature + harmonics                |
| 2     | Missile     | Threat       | Linear chirp signal (accelerating target)            |
| 3     | Jamming     | Interference | Gaussian white noise                                 |

---

## Model Architecture

```
Input (1000, 1)  ←  1D Radar Time-Series Signal
    │
    ▼
┌─────────────────────────────────┐
│   CNN BLOCK (Feature Extraction)│
│   Conv1D(64, k=5) + ReLU       │
│   BatchNormalization            │
│   MaxPooling1D(2)               │
│   Conv1D(64, k=5) + ReLU       │
│   BatchNormalization            │
│   MaxPooling1D(2)               │
│   Dropout(0.3)                  │
└─────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────┐
│   LSTM BLOCK (Temporal Learning)│
│   LSTM(64 units)                │
└─────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────┐
│   CLASSIFICATION HEAD           │
│   Dense(32) + ReLU + L2         │
│   Dropout(0.3)                  │
│   Dense(4, softmax)             │
└─────────────────────────────────┘
    │
    ▼
Output: [Bird, Drone, Missile, Jamming]
```

---

## Features

- **CNN-LSTM Hybrid Model:** 2-layer CNN for signal feature extraction + LSTM for temporal pattern learning
- **Physics-Based Data Generation:** Synthetic radar Doppler signatures based on real physics models
- **Streamlit Dashboard:** Interactive web UI with 4 modes:
  - 🔍 **Explore Signals** — Visualize radar signatures for each target class
  - 🎯 **Classify Signal** — Real-time classification with confidence scores
  - 🧠 **Train Model** — Train directly from the browser with configurable hyperparameters
  - 📊 **Architecture** — View model summary and training configuration
- **Early Stopping & LR Scheduling:** Smart training callbacks for optimal convergence
- **Comprehensive Evaluation:** Confusion matrix, classification report, accuracy/loss curves

---

## Tech Stack

- **Deep Learning:** TensorFlow / Keras (CNN-LSTM)
- **Data Generation:** NumPy (signal processing, chirp generation, amplitude modulation)
- **Frontend:** Streamlit
- **Visualization:** Matplotlib, Seaborn
- **Evaluation:** Scikit-learn
- **Deployment:** Docker

---

## Project Structure

```
├── app.py              # Streamlit dashboard (explore, classify, train, architecture)
├── radar_data.py       # Synthetic radar data generator (physics-based)
├── radar_model.py      # CNN-LSTM model architecture
├── train.py            # CLI training script with visualization
├── requirements.txt    # Python dependencies
├── Dockerfile          # Container deployment
├── README.md           # Documentation
│
└── [Generated after training]
    ├── radar_system.h5          # Trained model (HDF5)
    ├── radar_system.keras       # Trained model (Keras format)
    ├── sample_signals.png       # Example radar signatures
    ├── training_history.png     # Accuracy/Loss curves
    └── confusion_matrix.png     # Classification results
```

---

## Installation

```bash
git clone https://github.com/yourusername/radar-threat-classifier.git
cd radar-threat-classifier
pip install -r requirements.txt
```

---

## Usage

### Option 1: Train via CLI

```bash
python train.py
```

This will generate 5000 synthetic radar samples, train the CNN-LSTM for 10 epochs, display plots, and save the model.

### Option 2: Launch Streamlit Dashboard

```bash
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

### Option 3: Docker

```bash
docker build -t radar-classifier .
docker run -p 8501:8501 radar-classifier
```

---

## Expected Results

- **Training Accuracy:** ~95-99%
- **Test Accuracy:** ~90-98%
- **Training Time:** ~2-5 minutes (depending on hardware)

---

## Physics Background

### Doppler Radar Signatures

Each target class has a distinct Doppler signature based on its physical characteristics:

1. **Birds**: Periodic amplitude modulation from wing flapping (2-12 Hz)
2. **Drones**: High-frequency micro-Doppler from rotating propellers (50-150 Hz)
3. **Missiles**: Linear frequency chirp from constant acceleration
4. **Jamming**: Wideband noise from electronic interference

### Why CNN-LSTM?

- **CNN layers**: Extract local features (frequency patterns, amplitude shapes)
- **LSTM layer**: Capture temporal evolution (acceleration, periodic motion)
- **Hybrid approach**: Combines pattern recognition with sequence understanding

---

## Customization

Edit the `CONFIG` dictionary in `train.py`:

```python
CONFIG = {
    'num_samples': 5000,      # Increase for more data
    'epochs': 10,             # Increase for better training
    'batch_size': 32,         # Adjust based on GPU memory
    'learning_rate': 0.001,   # Tune for convergence
}
```

---

## License

This project is for educational and research purposes.
