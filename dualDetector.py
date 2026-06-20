"""
Main Experiment Script for Neurocomputing Submission
Information-Entropy-Driven Adaptive Fusion for Dual-Detector Anomaly Detection (DDF-AFS)

This script strictly follows the paper methodology:
- Detector G: MCD robust whitening + random projection
- Detector L: Spectral-normalized RNN autoencoder (for tabular data, sequence length = 1)
- DDF-AFS: Entropy-driven adaptive fusion (Equation 3)

Datasets (six tabular datasets):
- Credit Card (finance)
- UNSW_NB (network security)
- Blood (medical)
- Breast (medical)
- Libras (other)
- Led7 (other)

All datasets are low-dimensional tabular data, compatible with MCD.
For Detector L (RNN), tabular data is reshaped as (n_samples, 1, n_features).
"""

import numpy as np
import pandas as pd
import os
import time
import warnings
import random
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import MinCovDet
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, recall_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import matplotlib.cm as cm
from matplotlib import rcParams

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# Import data processing module
from dataProcess import get_dataset_loader

warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

# Set matplotlib parameters
rcParams['font.size'] = 12
rcParams['axes.labelsize'] = 12
rcParams['xtick.labelsize'] = 12
rcParams['ytick.labelsize'] = 12
rcParams['legend.fontsize'] = 10
rcParams['figure.titlesize'] = 14

# Set random seeds for reproducibility
def set_seed(seed=42):
    np.random.seed(seed)
    random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

set_seed(42)

# ============================================================================
# Color Scheme (Colorblind-friendly - no red-green)
# ============================================================================

COLORS = {
    'normal': '#2E86AB',      # Blue
    'anomaly': '#F18F01',     # Orange
    'detector_G': '#1B998B',  # Teal
    'detector_L': '#A23B72',  # Purple
    'ddf_afs': '#D81159',     # Crimson
    'entropy_G': '#1B998B',   # Teal
    'entropy_L': '#A23B72',   # Purple
}

# Colorblind-friendly palette (6 distinct colors, no red-green)
DATASET_COLORS = [
    '#2E86AB',  # Blue
    '#F18F01',  # Orange
    '#1B998B',  # Teal
    '#A23B72',  # Purple
    '#D81159',  # Crimson (dark pink, not red-green)
    '#3F7E6B',  # Sage
]

# High-contrast colors for panels (colorblind-friendly)
PANEL_COLORS = [
    '#2E86AB',  # Blue
    '#F18F01',  # Orange
    '#A23B72',  # Purple
]

# Different markers for each dataset
DATASET_MARKERS = ['o', 's', '^', 'D', 'v', 'P']

# ============================================================================
# Detector G: Global Statistical Detector
# ============================================================================

class GlobalStatisticalDetector:
    def __init__(self, proj_dim=20, random_seed=42):
        self.proj_dim = proj_dim
        self.random_seed = random_seed
        self.mcd = None
        self.projection_matrix = None
        self.centroid = None
        self.fitted = False
        self.scaler = None
        
    def fit(self, X_train):
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        self.mcd = MinCovDet(support_fraction=0.9, random_state=self.random_seed)
        self.mcd.fit(X_train_scaled)
        
        n_features = X_train_scaled.shape[1]
        np.random.seed(self.random_seed)
        random_matrix = np.random.randn(self.proj_dim, n_features)
        Q, R = np.linalg.qr(random_matrix.T)
        self.projection_matrix = Q[:, :self.proj_dim].T
        
        X_whitened = self._whiten(X_train_scaled)
        X_projected = self._project(X_whitened)
        self.centroid = np.mean(X_projected, axis=0)
        self.fitted = True
        return self
    
    def _whiten(self, X):
        X_centered = X - self.mcd.location_
        cov_inv = np.linalg.pinv(self.mcd.covariance_)
        reg = 1e-6
        max_reg = 1e-1
        while reg <= max_reg:
            try:
                L = np.linalg.cholesky(cov_inv + reg * np.eye(cov_inv.shape[0]))
                return X_centered @ L
            except np.linalg.LinAlgError:
                reg *= 10
                if reg > max_reg:
                    raise RuntimeError("Cholesky decomposition failed.")
        raise RuntimeError("Cholesky decomposition failed.")
    
    def _project(self, X_whitened):
        return X_whitened @ self.projection_matrix.T
    
    def get_features(self, X):
        if not self.fitted:
            raise ValueError("Detector must be fitted first.")
        X_scaled = self.scaler.transform(X)
        X_whitened = self._whiten(X_scaled)
        return self._project(X_whitened)
    
    def predict_score(self, X):
        features = self.get_features(X)
        scores = np.sum((features - self.centroid)**2, axis=1)
        return scores, features


# ============================================================================
# Detector L: Local Dynamic Detector
# ============================================================================

class LocalDynamicDetector:
    def __init__(self, hidden_dim=32, latent_dim=16, seq_len=1, 
                 spectral_norm=True, learning_rate=1e-3):
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.seq_len = seq_len
        self.spectral_norm = spectral_norm
        self.learning_rate = learning_rate
        self.model = None
        self.encoder = None
        self.fitted = False
        self.input_dim = None
        
    def _get_kernel_constraint(self):
        if self.spectral_norm:
            from tensorflow.keras.constraints import Constraint
            class SpectralNorm(Constraint):
                def __init__(self):
                    pass
                def __call__(self, w):
                    norm = tf.sqrt(tf.reduce_sum(tf.square(w)))
                    return w / (norm + 1e-8)
            return SpectralNorm()
        return None
    
    def _build_model(self, input_dim):
        constraint = self._get_kernel_constraint()
        
        encoder_input = layers.Input(shape=(self.seq_len, input_dim))
        h = layers.LSTM(self.hidden_dim, return_sequences=False,
                        kernel_constraint=constraint)(encoder_input)
        latent = layers.Dense(self.latent_dim, activation='relu',
                              kernel_constraint=constraint)(h)
        self.encoder = Model(encoder_input, latent, name='encoder')
        
        decoder_input = layers.Input(shape=(self.latent_dim,))
        h_dec = layers.Dense(self.hidden_dim, activation='relu',
                             kernel_constraint=constraint)(decoder_input)
        h_dec = layers.RepeatVector(self.seq_len)(h_dec)
        h_dec = layers.LSTM(self.hidden_dim, return_sequences=True,
                            kernel_constraint=constraint)(h_dec)
        h_dec = layers.LSTM(self.hidden_dim, return_sequences=True,
                            kernel_constraint=constraint)(h_dec)
        decoder_output = layers.TimeDistributed(
            layers.Dense(input_dim, activation='linear')
        )(h_dec)
        
        self.decoder = Model(decoder_input, decoder_output, name='decoder')
        
        encoded = self.encoder(encoder_input)
        decoded = self.decoder(encoded)
        self.model = Model(encoder_input, decoded, name='autoencoder')
        self.model.compile(optimizer=Adam(learning_rate=self.learning_rate), loss='mse')
        
    def fit(self, X_train, X_val=None, epochs=50, batch_size=256, verbose=0):
        self.input_dim = X_train.shape[1]
        self._build_model(self.input_dim)
        
        X_train_seq = X_train.reshape(-1, self.seq_len, self.input_dim)
        
        callbacks = []
        if X_val is not None:
            X_val_seq = X_val.reshape(-1, self.seq_len, self.input_dim)
            callbacks.append(EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True))
        else:
            X_val_seq = None
            
        self.model.fit(X_train_seq, X_train_seq,
                      epochs=epochs, batch_size=batch_size,
                      validation_data=(X_val_seq, X_val_seq) if X_val_seq is not None else None,
                      verbose=verbose, callbacks=callbacks)
        self.fitted = True
        return self
    
    def get_features(self, X):
        if not self.fitted:
            raise ValueError("Detector must be fitted first.")
        X_seq = X.reshape(-1, self.seq_len, self.input_dim)
        return self.encoder.predict(X_seq, verbose=0)
    
    def predict_score(self, X):
        if not self.fitted:
            raise ValueError("Detector must be fitted first.")
        X_seq = X.reshape(-1, self.seq_len, self.input_dim)
        reconstructions = self.model.predict(X_seq, verbose=0)
        scores = np.mean((X_seq - reconstructions)**2, axis=(1, 2))
        features = self.encoder.predict(X_seq, verbose=0)
        return scores, features


# ============================================================================
# Entropy Computation
# ============================================================================

def compute_entropy(features, n_bins=10, min_vals=None, max_vals=None):
    eps = 1e-12
    
    if min_vals is None or max_vals is None:
        min_vals = np.min(features, axis=0)
        max_vals = np.max(features, axis=0)
        range_vals = max_vals - min_vals
        range_vals[range_vals < 1e-10] = 1.0
        max_vals = min_vals + range_vals
    
    features_norm = (features - min_vals) / (max_vals - min_vals + 1e-10)
    features_norm = np.clip(features_norm, 0, 1)
    
    if np.isnan(features_norm).any() or np.isinf(features_norm).any():
        features_norm = np.nan_to_num(features_norm, nan=0.5, posinf=1.0, neginf=0.0)
    
    bin_indices = np.floor(features_norm * n_bins).astype(np.int64)
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)
    
    entropies = []
    for i in range(features.shape[0]):
        counts = np.bincount(bin_indices[i], minlength=n_bins)
        probs = counts / (counts.sum() + eps)
        ent = -np.sum(probs * np.log2(probs + eps))
        entropies.append(ent)
    
    return np.array(entropies), min_vals, max_vals


# ============================================================================
# DDF-AFS: Adaptive Fusion
# ============================================================================

def compute_ddf_afs_weight(entropy_G, entropy_L, smoothing=1e-6):
    weight_L = (entropy_L + smoothing) / (entropy_G + entropy_L + 2 * smoothing)
    return weight_L


# ============================================================================
# Evaluation Metrics
# ============================================================================

def compute_metrics(y_true, scores, threshold_percentile=95):
    try:
        auc_roc = roc_auc_score(y_true, scores)
    except:
        auc_roc = 0.5
    
    try:
        ap = average_precision_score(y_true, scores)
    except:
        ap = 0.0
    
    normal_scores = scores[y_true == 0]
    if len(normal_scores) > 0:
        threshold = np.percentile(normal_scores, threshold_percentile)
    else:
        threshold = np.percentile(scores, threshold_percentile)
    
    y_pred = (scores > threshold).astype(int)
    
    return {
        'AUC-ROC': auc_roc,
        'AP': ap,
        'F1': f1_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0)
    }


# ============================================================================
# Main Experiment Function
# ============================================================================

def run_experiment(dataset_name, data_dir='./data', results_dir='./results'):
    print(f"\n{'='*60}")
    print(f"Running DDF-AFS on {dataset_name}")
    print(f"{'='*60}")
    
    os.makedirs(results_dir, exist_ok=True)
    
    loader_func, _ = get_dataset_loader(dataset_name, data_dir)
    X, y = loader_func()
    
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=1/3, random_state=42, stratify=y_temp)
    
    X_train_normal = X_train[y_train == 0]
    X_val_normal = X_val[y_val == 0]
    
    print(f"Training samples (normal): {X_train_normal.shape[0]}")
    print(f"Validation samples: {X_val.shape[0]} (normal: {X_val_normal.shape[0]})")
    print(f"Test samples: {X_test.shape[0]} (anomaly ratio: {np.mean(y_test):.4f})")
    
    start_time = time.time()
    
    print("\n--- Detector G (Global Statistical) ---")
    detector_G = GlobalStatisticalDetector(proj_dim=20, random_seed=42)
    detector_G.fit(X_train_normal)
    
    print("\n--- Detector L (Local Dynamic RNN) ---")
    detector_L = LocalDynamicDetector(
        hidden_dim=32,
        latent_dim=16,
        seq_len=1,
        spectral_norm=True,
        learning_rate=1e-3
    )
    detector_L.fit(X_train_normal, X_val_normal, epochs=50, batch_size=256)
    
    train_time = time.time() - start_time
    
    start_time = time.time()
    
    scores_G, features_G = detector_G.predict_score(X_test)
    scores_L, features_L = detector_L.predict_score(X_test)
    
    scores_G_val, features_G_val = detector_G.predict_score(X_val)
    scores_L_val, features_L_val = detector_L.predict_score(X_val)
    
    entropy_G_val, min_G, max_G = compute_entropy(features_G_val, n_bins=10)
    entropy_G, _, _ = compute_entropy(features_G, n_bins=10, min_vals=min_G, max_vals=max_G)
    
    entropy_L_val, min_L, max_L = compute_entropy(features_L_val, n_bins=10)
    entropy_L, _, _ = compute_entropy(features_L, n_bins=10, min_vals=min_L, max_vals=max_L)
    
    weights_L = compute_ddf_afs_weight(entropy_G, entropy_L, smoothing=1e-6)
    weights_G = 1 - weights_L
    
    scores_ddf_afs = weights_G * scores_G + weights_L * scores_L
    
    inference_time = time.time() - start_time
    
    metrics_ddf_afs = compute_metrics(y_test, scores_ddf_afs)
    
    results = {
        'Dataset': dataset_name,
        'DDF_AFS': metrics_ddf_afs,
        'Train_Time': train_time,
        'Inference_Time': inference_time,
        'Num_Samples': len(y_test),
        'Anomaly_Ratio': np.mean(y_test)
    }
    
    print(f"\n{'='*60}")
    print(f"DDF-AFS Results for {dataset_name}")
    print(f"{'='*60}")
    print(f"AUC-ROC: {metrics_ddf_afs['AUC-ROC']:.4f}")
    print(f"AP:      {metrics_ddf_afs['AP']:.4f}")
    print(f"F1:      {metrics_ddf_afs['F1']:.4f}")
    print(f"Recall:  {metrics_ddf_afs['Recall']:.4f}")
    print(f"\nTrain Time: {train_time:.2f}s, Inference Time: {inference_time:.2f}s")
    
    plot_data = {
        'dataset_name': dataset_name,
        'y_true': y_test,
        'scores_G': scores_G,
        'scores_L': scores_L,
        'scores_ddf_afs': scores_ddf_afs,
        'weights_L': weights_L,
        'weights_G': weights_G,
        'entropy_G': entropy_G,
        'entropy_L': entropy_L,
        'features_G': features_G,
        'features_L': features_L,
        'metrics': results
    }
    
    return results, plot_data


# ============================================================================
# Main Execution
# ============================================================================

def main():
    datasets = ['Credit_Card', 'Breast', 'Libras', 'Blood', 'Led7', 'UNSW_NB']
    
    results_dir = './results'
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(os.path.join(results_dir, 'figures'), exist_ok=True)
    
    all_results = {}
    all_plot_data = {}
    
    for dataset_name in datasets:
        try:
            results, plot_data = run_experiment(dataset_name, data_dir='./data', results_dir=results_dir)
            all_results[dataset_name] = results
            all_plot_data[dataset_name] = plot_data
        except Exception as e:
            print(f"Error on {dataset_name}: {e}")
            import traceback
            traceback.print_exc()
    
    metrics_data = []
    time_data = []
    
    for dataset_name, results in all_results.items():
        metrics_data.append({
            'Dataset': dataset_name,
            'Method': 'DDF-AFS',
            'AUC-ROC': results['DDF_AFS']['AUC-ROC'],
            'AP': results['DDF_AFS']['AP'],
            'F1': results['DDF_AFS']['F1'],
            'Recall': results['DDF_AFS']['Recall'],
            'Num_Samples': results['Num_Samples'],
            'Anomaly_Ratio': results['Anomaly_Ratio']
        })
        
        time_data.append({
            'Dataset': dataset_name,
            'Train_Time(s)': results['Train_Time'],
            'Inference_Time(s)': results['Inference_Time'],
            'Num_Samples': results['Num_Samples']
        })
    
    df_metrics = pd.DataFrame(metrics_data)
    df_time = pd.DataFrame(time_data)
    
    df_metrics.to_csv(os.path.join(results_dir, 'metrics.csv'), index=False)
    df_time.to_csv(os.path.join(results_dir, 'time.csv'), index=False)
    
    print(f"\n{'='*60}")
    print("Results saved to:")
    print(f"  - {os.path.join(results_dir, 'metrics.csv')}")
    print(f"  - {os.path.join(results_dir, 'time.csv')}")
    print(f"{'='*60}")
    
    generate_main_figure(all_plot_data, results_dir)
    generate_supplementary_figure(all_plot_data, results_dir)
    
    print("\nDone!")


# ============================================================================
# Main Figure Generation (2 rows x 2 columns)
# ============================================================================

def generate_main_figure(all_plot_data, results_dir):
    """
    Generate the main figure with 4 subplots arranged as 2 rows x 2 columns.
    Subplot (d) is split into three panels:
    - High-score: Credit Card
    - Mid-score: Led7, Blood
    - Low-score: Breast, Libras, UNSW_NB
    """
    
    FONTSIZE = 12
    datasets = list(all_plot_data.keys())
    dataset_labels = [d.replace('_', ' ') for d in datasets]
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # ========================================================================
    # Subplot (a): Entropy vs Weight Scatter Plot
    # ========================================================================
    ax = axes[0, 0]
    
    for i, dataset in enumerate(datasets):
        plot_data = all_plot_data[dataset]
        entropy_G = plot_data['entropy_G']
        entropy_L = plot_data['entropy_L']
        weights_L = plot_data['weights_L']
        
        scatter = ax.scatter(entropy_G, entropy_L, c=weights_L, 
                            cmap='viridis', alpha=0.7, s=60,
                            edgecolors='black', linewidth=0.3,
                            label=dataset_labels[i])
    
    ax.set_xlabel('Entropy (Global Features)', fontsize=FONTSIZE)
    ax.set_ylabel('Entropy (Local Features)', fontsize=FONTSIZE)
    ax.set_title('(a) Entropy vs Adaptive Weight', fontsize=FONTSIZE, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Weight (Local Detector)', fontsize=FONTSIZE)
    cbar.ax.tick_params(labelsize=FONTSIZE)
    ax.legend(loc='upper left', fontsize=10, ncol=2, framealpha=0.8)
    
    # ========================================================================
    # Subplot (b): Global vs Local Entropy Comparison
    # ========================================================================
    ax = axes[0, 1]
    
    entropy_data = []
    positions = []
    labels = []
    
    for i, dataset in enumerate(datasets):
        plot_data = all_plot_data[dataset]
        entropy_G = plot_data['entropy_G']
        entropy_L = plot_data['entropy_L']
        
        entropy_data.append(entropy_G)
        entropy_data.append(entropy_L)
        positions.append(2*i)
        positions.append(2*i + 1)
        labels.append(f'{dataset_labels[i]}\nG')
        labels.append(f'{dataset_labels[i]}\nL')
    
    bp = ax.boxplot(entropy_data, positions=positions, widths=0.6,
                   patch_artist=True, showmeans=True,
                   meanprops={'marker': 'D', 'markerfacecolor': 'white', 
                             'markeredgecolor': 'black', 'markersize': 6})
    
    for i, box in enumerate(bp['boxes']):
        if i % 2 == 0:
            box.set_facecolor('cyan')
            box.set_alpha(0.7)
        else:
            box.set_facecolor('blue')
            box.set_alpha(0.5)
            
            
    for i, median in enumerate(bp['medians']):
        if i % 2 == 0:
            median.set_color('red')   
            median.set_linewidth(2.5)
        else:
            median.set_color('red')  
            median.set_linewidth(2.5)
    
    #ax.set_xlabel('Dataset', fontsize=FONTSIZE)
    ax.set_ylabel('Entropy (bits)', fontsize=FONTSIZE)
    ax.set_title('(b) Global vs. Local Entropy Distribution', fontsize=FONTSIZE, fontweight='bold')
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=30, fontsize=FONTSIZE, ha='right')
    ax.grid(True, alpha=0.3, axis='y')
    
    legend_elements = [
        Patch(facecolor='cyan', alpha=0.9, label='Global Entropy'),
        Patch(facecolor='blue', alpha=0.6, label='Local Entropy')
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=FONTSIZE)
    
    # ========================================================================
    # Subplot (c): Weight Distribution Histogram
    # ========================================================================
    ax = axes[1, 0]
    
    for i, dataset in enumerate(datasets):
        plot_data = all_plot_data[dataset]
        weights = plot_data['weights_L']
        ax.hist(weights, bins=25, alpha=0.5, label=dataset_labels[i], 
                density=True, edgecolor='black', linewidth=0.5,
                color=DATASET_COLORS[i % len(DATASET_COLORS)])
    
    ax.set_xlabel('Weight (Local Detector)', fontsize=FONTSIZE)
    ax.set_ylabel('Density', fontsize=FONTSIZE)
    ax.set_title('(c) Adaptive Weight Distribution', fontsize=FONTSIZE, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10, ncol=2, framealpha=0.8)
    ax.grid(True, alpha=0.3)
    
    # ========================================================================
    # Subplot (d): Score Distribution - THREE PANELS (High/Mid/Low)
    # ========================================================================
    ax = axes[1, 1]
    ax.set_axis_off()
    
    left, bottom, width, height = ax.get_position().bounds
    panel_width = width / 3.5  # Slightly narrower panels with more spacing
    spacing = width * 0.12  # Increased spacing between panels
    
    # Panel 1: High-score (Credit Card)
    ax1 = fig.add_axes([left, bottom, panel_width, height])
    # Panel 2: Mid-score (Led7, Blood)
    ax2 = fig.add_axes([left + panel_width + spacing, bottom, panel_width, height])
    # Panel 3: Low-score (Breast, Libras, UNSW_NB)
    ax3 = fig.add_axes([left + 2*(panel_width + spacing), bottom, panel_width, height])
    
    # High-contrast colors for each panel
    panel_colors = ['red', '#F18F01', 'blue']  # Blue, Orange, Purple
    
    # ---- Panel 1: High-score (Credit Card) ----
    if 'Credit_Card' in datasets:
        plot_data = all_plot_data['Credit_Card']
        scores = plot_data['scores_ddf_afs']
        y_true = plot_data['y_true']
        color = panel_colors[0]
        
        scores_normalized = (scores - np.min(scores)) / (np.max(scores) - np.min(scores) + 1e-10)
        
        ax1.hist(scores_normalized[y_true == 0], bins=30, alpha=0.95, 
                label='Normal', color=color, edgecolor='red', linewidth=3.0,rwidth=0.85)
        ax1.hist(scores_normalized[y_true == 1], bins=30, alpha=0.95,
                label='Anomaly', color=color, edgecolor='black', linewidth=5.0,
                hatch='/')
        
        ax1.set_xlabel('Normalized Score', fontsize=FONTSIZE)
        ax1.set_ylabel('Frequency', fontsize=FONTSIZE)
        ax1.set_title('High Score\n(Credit Card)', fontsize=FONTSIZE, fontweight='bold')
        ax1.legend(loc='upper right', fontsize=10)
        ax1.grid(True, alpha=0.3)
    
    # ---- Panel 2: Mid-score (Led7, Blood) ----
    mid_score_datasets = ['Led7', 'Blood']
    for i, dataset in enumerate(mid_score_datasets):
        if dataset not in datasets:
            continue
        plot_data = all_plot_data[dataset]
        scores = plot_data['scores_ddf_afs']
        y_true = plot_data['y_true']
        idx = datasets.index(dataset)
        color = panel_colors[1]
        
        scores_normalized = (scores - np.min(scores)) / (np.max(scores) - np.min(scores) + 1e-10)
        
        ax2.hist(scores_normalized[y_true == 0], bins=30, alpha=0.35, 
                label=f'{dataset_labels[idx]} (N)', 
                color=color, edgecolor='none')
        ax2.hist(scores_normalized[y_true == 1], bins=30, alpha=0.85,
                label=f'{dataset_labels[idx]} (A)',
                color=color, edgecolor='black', linewidth=0.8,
                hatch='/' * ((i % 2) + 1))
    
    ax2.set_xlabel('Normalized Score', fontsize=FONTSIZE)
    ax2.set_ylabel('Frequency', fontsize=FONTSIZE)
    ax2.set_title('Mid Score\n(Led7, Blood)', fontsize=FONTSIZE, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # ---- Panel 3: Low-score (Breast, Libras, UNSW_NB) ----
    low_score_datasets = ['Breast', 'Libras', 'UNSW_NB']
    for i, dataset in enumerate(low_score_datasets):
        if dataset not in datasets:
            continue
        plot_data = all_plot_data[dataset]
        scores = plot_data['scores_ddf_afs']
        y_true = plot_data['y_true']
        idx = datasets.index(dataset)
        color = panel_colors[2]
        
        scores_normalized = (scores - np.min(scores)) / (np.max(scores) - np.min(scores) + 1e-10)
        
        ax3.hist(scores_normalized[y_true == 0], bins=30, alpha=0.4, 
                label=f'{dataset_labels[idx]} (N)', 
                color=color, edgecolor='none')
        ax3.hist(scores_normalized[y_true == 1], bins=30, alpha=0.95,
                label=f'{dataset_labels[idx]} (A)',
                color=color, edgecolor='black', linewidth=3.8,
                hatch='/' * ((i % 3) + 1))
    
    ax3.set_xlabel('Normalized Score', fontsize=FONTSIZE)
    ax3.set_ylabel('Frequency', fontsize=FONTSIZE)
    ax3.set_title('Low Score\n(Breast, Libras, UNSW_NB)', fontsize=FONTSIZE, fontweight='bold')
    ax3.legend(loc='upper right', fontsize=9)
    ax3.grid(True, alpha=0.3)
    
    # Add overall title for subplot (d)
    fig.text(0.75, 0.02, '(d) Score Distribution (All Datasets)', 
             ha='center', fontsize=FONTSIZE, fontweight='bold')
    
    
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.07)
    
    # Save as PNG with 300 DPI
    plt.savefig(os.path.join(results_dir, 'figures', 'main_figure.png'), 
                dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(results_dir, 'figures', 'main_figure.pdf'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Main figure saved to {os.path.join(results_dir, 'figures', 'main_figure.png')}")


# ============================================================================
# Supplementary Figure Generation (2 rows x 3 columns)
# ============================================================================

def generate_supplementary_figure(all_plot_data, results_dir):
    """
    Generate supplementary figure with 6 subplots arranged as 2 rows x 3 columns.
    """
    
    FONTSIZE = 12
    datasets = list(all_plot_data.keys())
    dataset_labels = [d.replace('_', ' ') for d in datasets]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # ========================================================================
    # Subplot (a): AP Bar Chart
    # ========================================================================
    ax = axes[0, 0]
    ap_values = []
    for dataset in datasets:
        metrics = all_plot_data[dataset]['metrics']
        ap_values.append(metrics['DDF_AFS']['AP'])
    
    bars = ax.bar(dataset_labels, ap_values, color=COLORS['ddf_afs'],
                 edgecolor='black', linewidth=0.8)
    
    ax.set_xlabel('Dataset', fontsize=FONTSIZE)
    ax.set_ylabel('Average Precision', fontsize=FONTSIZE)
    ax.set_title('(a) DDF-AFS Average Precision', fontsize=FONTSIZE, fontweight='bold')
    ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, ap_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.3f}', ha='center', va='bottom', fontsize=FONTSIZE)
    
    # ========================================================================
    # Subplot (b): F1-Score Bar Chart
    # ========================================================================
    ax = axes[0, 1]
    f1_values = []
    for dataset in datasets:
        metrics = all_plot_data[dataset]['metrics']
        f1_values.append(metrics['DDF_AFS']['F1'])
    
    bars = ax.bar(dataset_labels, f1_values, color=COLORS['detector_L'],
                 edgecolor='black', linewidth=0.8)
    
    ax.set_xlabel('Dataset', fontsize=FONTSIZE)
    ax.set_ylabel('F1-Score', fontsize=FONTSIZE)
    ax.set_title('(b) DDF-AFS F1-Score', fontsize=FONTSIZE, fontweight='bold')
    ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, f1_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.3f}', ha='center', va='bottom', fontsize=FONTSIZE)
    
    # ========================================================================
    # Subplot (c): Recall Bar Chart
    # ========================================================================
    ax = axes[0, 2]
    recall_values = []
    for dataset in datasets:
        metrics = all_plot_data[dataset]['metrics']
        recall_values.append(metrics['DDF_AFS']['Recall'])
    
    bars = ax.bar(dataset_labels, recall_values, color=COLORS['detector_G'],
                 edgecolor='black', linewidth=0.8)
    
    ax.set_xlabel('Dataset', fontsize=FONTSIZE)
    ax.set_ylabel('Recall', fontsize=FONTSIZE)
    ax.set_title('(c) DDF-AFS Recall', fontsize=FONTSIZE, fontweight='bold')
    ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, recall_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.3f}', ha='center', va='bottom', fontsize=FONTSIZE)
    
    # ========================================================================
    # Subplot (d): AUC-ROC Bar Chart
    # ========================================================================
    ax = axes[1, 0]
    
    auc_values = []
    for dataset in datasets:
        metrics = all_plot_data[dataset]['metrics']
        auc_values.append(metrics['DDF_AFS']['AUC-ROC'])
    
    bars = ax.bar(dataset_labels, auc_values, color=COLORS['normal'],
                 edgecolor='black', linewidth=0.8)
    
    ax.set_xlabel('Dataset', fontsize=FONTSIZE)
    ax.set_ylabel('AUC-ROC', fontsize=FONTSIZE)
    ax.set_title('(d) DDF-AFS AUC-ROC', fontsize=FONTSIZE, fontweight='bold')
    ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, auc_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.3f}', ha='center', va='bottom', fontsize=FONTSIZE)
    
    # ========================================================================
    # Subplot (e): Feature Space PCA - FIXED: No red-green, adjusted axes
    # ========================================================================
    ax = axes[1, 1]
    
    # Colorblind-friendly colors for PCA (no red-green)
    pca_colors = [
        'blue',  # Blue
        '#F18F01',  # Orange
        'black',  # Teal
        '#A23B72',  # Purple
        'cyan',  # Crimson (dark pink)
        'red',  # Sage
    ]
    
    for i, dataset in enumerate(datasets):
        plot_data = all_plot_data[dataset]
        features_G = plot_data['features_G']
        features_L = plot_data['features_L']
        y_true = plot_data['y_true']
        color = pca_colors[i % len(pca_colors)]
        marker = DATASET_MARKERS[i % len(DATASET_MARKERS)]
        
        features_combined = np.concatenate([features_G, features_L], axis=1)
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features_combined)
        pca = PCA(n_components=2)
        features_2d = pca.fit_transform(features_scaled)
        
        # Normal samples - transparent
        ax.scatter(features_2d[y_true==0, 0], features_2d[y_true==0, 1],
                  alpha=0.15, s=20, color=color, marker=marker, edgecolors='none')
        # Anomaly samples - bold
        ax.scatter(features_2d[y_true==1, 0], features_2d[y_true==1, 1],
                  alpha=0.9, s=60, color=color, marker=marker,
                  edgecolors='none', label=dataset_labels[i])
    
    # Set axes limits
    ax.set_xlim([-40, 100])
    ax.set_ylim([-20, 40])
    
    ax.set_xlabel('PC1', fontsize=FONTSIZE)
    ax.set_ylabel('PC2', fontsize=FONTSIZE)
    ax.set_title('(e) Feature Space PCA (All Datasets)', 
                fontsize=FONTSIZE, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10, ncol=2, framealpha=0.8)
    ax.grid(True, alpha=0.3)
    
    # ========================================================================
    # Subplot (f): Bin Number Sensitivity Analysis
    # ========================================================================
    ax = axes[1, 2]
    
    bin_values = [5, 10, 15, 20, 25, 30]
    bin_results = {dataset: [] for dataset in datasets}
    
    for dataset in datasets:
        plot_data = all_plot_data[dataset]
        features_G = plot_data['features_G']
        features_L = plot_data['features_L']
        
        for n_bins in bin_values:
            entropy_G_val, min_G, max_G = compute_entropy(features_G, n_bins=n_bins)
            entropy_G, _, _ = compute_entropy(features_G, n_bins=n_bins, min_vals=min_G, max_vals=max_G)
            entropy_L_val, min_L, max_L = compute_entropy(features_L, n_bins=n_bins)
            entropy_L, _, _ = compute_entropy(features_L, n_bins=n_bins, min_vals=min_L, max_vals=max_L)
            
            avg_entropy_G = np.mean(entropy_G)
            avg_entropy_L = np.mean(entropy_L)
            bin_results[dataset].append(avg_entropy_G / (avg_entropy_G + avg_entropy_L + 1e-12))
    
    # Use colorblind-friendly colors (no red-green)
    for i, dataset in enumerate(datasets):
        marker = DATASET_MARKERS[i % len(DATASET_MARKERS)]
        color = pca_colors[i % len(pca_colors)]
        ax.plot(bin_values, bin_results[dataset], marker + '-', 
               label=dataset_labels[i], linewidth=2.5, markersize=10,
               color=color)
    
    ax.set_xlabel('Number of Bins (B)', fontsize=FONTSIZE)
    ax.set_ylabel('Global Entropy Proportion', fontsize=FONTSIZE)
    ax.set_title('(f) Bin Number Sensitivity Analysis', fontsize=FONTSIZE, fontweight='bold')
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, linewidth=1.5)
    ax.legend(loc='best', fontsize=9, framealpha=0.8)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save as PNG with 300 DPI
    plt.savefig(os.path.join(results_dir, 'figures', 'supplementary_figure.png'), 
                dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(results_dir, 'figures', 'supplementary_figure.pdf'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Supplementary figure saved to {os.path.join(results_dir, 'figures', 'supplementary_figure.png')}")


if __name__ == "__main__":
    main()