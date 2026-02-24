"""
Radar Data Generator Module
============================
Generates synthetic 1D radar time-series data for threat classification.
Based on simplified physics models for different target signatures.

Classes:
    0 - Bird (Non-Threat): Low frequency + amplitude modulation (wing flapping)
    1 - Drone (Non-Threat): High frequency rotor signature + varying offset
    2 - Missile (Threat): Linear chirp signal (accelerating target)
    3 - Jamming/Noise: Gaussian noise (electronic interference)
"""

import numpy as np
from sklearn.model_selection import train_test_split


class RadarGenerator:
    """
    Generates synthetic radar return signals for classification tasks.
    
    Each signal simulates the Doppler signature of different targets
    as they would appear in a radar's baseband processor.
    """
    
    def __init__(self, num_samples: int = 1000, time_steps: int = 1000, 
                 sample_rate: float = 1000.0, random_seed: int = 42):
        """
        Initialize the radar data generator.
        
        Args:
            num_samples: Total number of samples to generate
            time_steps: Length of each time-series signal
            sample_rate: Sampling frequency in Hz
            random_seed: Seed for reproducibility
        """
        self.num_samples = num_samples
        self.time_steps = time_steps
        self.sample_rate = sample_rate
        self.random_seed = random_seed
        
        # Time vector for signal generation
        self.t = np.linspace(0, time_steps / sample_rate, time_steps)
        
        # Class labels mapping
        self.class_names = ['Bird', 'Drone', 'Missile', 'Jamming']
        self.threat_levels = ['Non-Threat', 'Non-Threat', 'Threat', 'Interference']
        
        np.random.seed(random_seed)
    
    def _generate_bird_signal(self) -> np.ndarray:
        """
        Generate bird radar signature.
        
        Physics: Birds have slow, periodic wing flapping motion.
        Model: Low frequency sine wave with amplitude modulation.
        Typical Doppler: 2-10 Hz (slow movement + wing beats)
        """
        # Base frequency: slow movement (2-8 Hz)
        base_freq = np.random.uniform(2, 8)
        
        # Flapping frequency: wing beat modulation (3-12 Hz)
        flap_freq = np.random.uniform(3, 12)
        
        # Amplitude modulation depth (simulates wing RCS variation)
        mod_depth = np.random.uniform(0.3, 0.7)
        
        # Generate signal with amplitude modulation
        carrier = np.sin(2 * np.pi * base_freq * self.t)
        modulation = 1 + mod_depth * np.sin(2 * np.pi * flap_freq * self.t)
        
        signal = carrier * modulation
        
        # Add small random noise (environmental)
        noise = np.random.normal(0, 0.1, self.time_steps)
        
        return self._normalize(signal + noise)
    
    def _generate_drone_signal(self) -> np.ndarray:
        """
        Generate drone radar signature.
        
        Physics: Drone rotors create high-frequency micro-Doppler signatures.
        Model: High frequency sine (rotor) + varying DC offset (body movement).
        Typical Doppler: 50-200 Hz rotor signature
        """
        # Rotor frequency: high frequency component (50-150 Hz)
        rotor_freq = np.random.uniform(50, 150)
        
        # Number of rotor blades effect (harmonics)
        num_blades = np.random.choice([2, 3, 4])
        
        # Body movement: slow varying offset
        body_freq = np.random.uniform(0.5, 3)
        body_amplitude = np.random.uniform(0.2, 0.5)
        
        # Generate multi-rotor signature
        rotor_signal = np.sin(2 * np.pi * rotor_freq * self.t)
        
        # Add blade harmonics
        for harmonic in range(2, num_blades + 1):
            amplitude = 1.0 / harmonic
            rotor_signal += amplitude * np.sin(2 * np.pi * rotor_freq * harmonic * self.t)
        
        # Add body movement offset
        body_offset = body_amplitude * np.sin(2 * np.pi * body_freq * self.t)
        
        signal = rotor_signal + body_offset
        
        # Add noise
        noise = np.random.normal(0, 0.15, self.time_steps)
        
        return self._normalize(signal + noise)
    
    def _generate_missile_signal(self) -> np.ndarray:
        """
        Generate missile/fast-mover radar signature.
        
        Physics: Accelerating target causes frequency shift over time (chirp).
        Model: Linear chirp signal (frequency increases linearly).
        This simulates increasing Doppler shift from acceleration.
        """
        # Start frequency (initial velocity Doppler)
        f0 = np.random.uniform(10, 30)
        
        # End frequency (final velocity Doppler) - much higher due to acceleration
        f1 = np.random.uniform(100, 200)
        
        # Chirp rate (acceleration signature)
        chirp_rate = (f1 - f0) / self.t[-1]
        
        # Generate linear chirp: f(t) = f0 + k*t
        instantaneous_freq = f0 + chirp_rate * self.t
        phase = 2 * np.pi * (f0 * self.t + 0.5 * chirp_rate * self.t**2)
        
        signal = np.sin(phase)
        
        # Add slight amplitude increase (approaching target = stronger return)
        amplitude_ramp = np.linspace(0.7, 1.0, self.time_steps)
        signal = signal * amplitude_ramp
        
        # Add minimal noise (clean signature from strong return)
        noise = np.random.normal(0, 0.08, self.time_steps)
        
        return self._normalize(signal + noise)
    
    def _generate_jamming_signal(self) -> np.ndarray:
        """
        Generate jamming/noise signature.
        
        Physics: Electronic jamming or clutter appears as wideband noise.
        Model: Gaussian white noise (no coherent signal structure).
        """
        # Pure Gaussian noise with varying power levels
        noise_power = np.random.uniform(0.8, 1.2)
        signal = np.random.normal(0, noise_power, self.time_steps)
        
        # Occasionally add burst interference
        if np.random.random() > 0.5:
            burst_start = np.random.randint(0, self.time_steps - 100)
            burst_length = np.random.randint(50, 150)
            burst_end = min(burst_start + burst_length, self.time_steps)
            signal[burst_start:burst_end] *= np.random.uniform(1.5, 2.5)
        
        return self._normalize(signal)
    
    def _normalize(self, signal: np.ndarray) -> np.ndarray:
        """Normalize signal to [-1, 1] range."""
        max_val = np.max(np.abs(signal))
        if max_val > 0:
            return signal / max_val
        return signal
    
    def generate_sample(self, class_id: int) -> np.ndarray:
        """
        Generate a single radar sample for the specified class.
        
        Args:
            class_id: Target class (0=Bird, 1=Drone, 2=Missile, 3=Jamming)
            
        Returns:
            1D numpy array of shape (time_steps,)
        """
        generators = {
            0: self._generate_bird_signal,
            1: self._generate_drone_signal,
            2: self._generate_missile_signal,
            3: self._generate_jamming_signal
        }
        
        if class_id not in generators:
            raise ValueError(f"Invalid class_id: {class_id}. Must be 0-3.")
        
        return generators[class_id]()
    
    def generate_dataset(self, test_size: float = 0.2):
        """
        Generate complete train/test dataset.
        
        Args:
            test_size: Fraction of data to use for testing (default 0.2)
            
        Returns:
            X_train, X_test, y_train, y_test: Split datasets
            - X shape: (num_samples, time_steps, 1)
            - y shape: (num_samples,)
        """
        samples_per_class = self.num_samples // 4
        
        X = []
        y = []
        
        print("Generating synthetic radar data...")
        print(f"  Samples per class: {samples_per_class}")
        print(f"  Signal length: {self.time_steps} time steps")
        print()
        
        for class_id in range(4):
            print(f"  Generating Class {class_id} ({self.class_names[class_id]})...")
            for _ in range(samples_per_class):
                signal = self.generate_sample(class_id)
                X.append(signal)
                y.append(class_id)
        
        # Convert to numpy arrays
        X = np.array(X)
        y = np.array(y)
        
        # Reshape X to (samples, time_steps, 1) for Conv1D input
        X = X.reshape(-1, self.time_steps, 1)
        
        # Split into train/test sets
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_seed, stratify=y
        )
        
        print(f"\nDataset generated successfully!")
        print(f"  Training samples: {len(X_train)}")
        print(f"  Testing samples: {len(X_test)}")
        print(f"  Input shape: {X_train.shape[1:]}")
        
        return X_train, X_test, y_train, y_test
    
    def get_class_info(self):
        """Return class names and threat level mapping."""
        return {
            'class_names': self.class_names,
            'threat_levels': self.threat_levels,
            'num_classes': 4
        }


# Quick test when run directly
if __name__ == "__main__":
    generator = RadarGenerator(num_samples=100, time_steps=1000)
    X_train, X_test, y_train, y_test = generator.generate_dataset()
    
    print(f"\nSample shapes:")
    print(f"  X_train: {X_train.shape}")
    print(f"  y_train: {y_train.shape}")
