"""
Bayesian Deep Learning Framework for Pesticide Transport - Demo Version

This is a simplified demonstration of the complete framework.
For full dataset and COMSOL model, contact: qupengfeiyt@163.com

Author: Pengfei Qu
Affiliation: Shandong Technology and Business University
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

print("="*60)
print("Bayesian Deep Learning for Pesticide Transport - Demo")
print("="*60)

# ============================================================================
# 1. Generate Demo Data (Simplified)
# ============================================================================
print("\n[1/7] Generating demo dataset...")

def generate_demo_data(n_samples=600):
    """Generate synthetic demo data mimicking pesticide transport"""
    # 30 input parameters (simplified ranges)
    X_params = np.random.rand(n_samples, 30) * 2 - 1  # Normalized

    # Spatial coordinates: r (0-1.25m), z (-1.3-0m)
    r = np.random.rand(n_samples, 1) * 1.25
    z = -np.random.rand(n_samples, 1) * 1.3

    # Temporal coordinate: t (0-365 days)
    t = np.random.rand(n_samples, 1) * 365

    # Combine inputs
    X = np.hstack([X_params, r, z, t])

    # Synthetic targets (simplified physics-inspired)
    c_a = np.exp(-0.01 * t.flatten()) * (1 + 0.5 * np.sin(r.flatten()))
    c_asx = 0.5 * (1 - np.exp(-0.01 * t.flatten())) * (1 + 0.3 * np.cos(r.flatten()))
    c_asn = 0.1 * (1 - np.exp(-0.005 * t.flatten())) * (1 + 0.2 * np.sin(z.flatten()))

    # Add noise
    c_a += np.random.randn(n_samples) * 0.05
    c_asx += np.random.randn(n_samples) * 0.02
    c_asn += np.random.randn(n_samples) * 0.01

    y = np.column_stack([c_a, c_asx, c_asn])

    return X, y

X, y = generate_demo_data(600)
print(f"  Generated {X.shape[0]} samples with {X.shape[1]} features")
print(f"  Target variables: c_a, c_asx, c_asn")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.167, random_state=42)

# Standardize
scaler_X = StandardScaler()
scaler_y = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)
y_train_scaled = scaler_y.fit_transform(y_train)
y_test_scaled = scaler_y.transform(y_test)

# Convert to tensors
X_train_t = torch.FloatTensor(X_train_scaled)
y_train_t = torch.FloatTensor(y_train_scaled)
X_test_t = torch.FloatTensor(X_test_scaled)
y_test_t = torch.FloatTensor(y_test_scaled)

print(f"  Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

# ============================================================================
# 2. Define Three-Branch Neural Network
# ============================================================================
print("\n[2/7] Building three-branch neural network...")

class ThreeBranchNN(nn.Module):
    """Simplified three-branch architecture"""
    def __init__(self, dropout_rate=0.0):
        super().__init__()
        self.dropout_rate = dropout_rate

        # Parameter branch (30 inputs)
        self.param_branch = nn.Sequential(
            nn.Linear(30, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 32)
        )

        # Spatial branch (2 inputs: r, z)
        self.spatial_branch = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, 16)
        )

        # Temporal branch (1 input: t)
        self.temporal_branch = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(),
            nn.Linear(16, 16)
        )

        # Fusion and output (3 outputs: c_a, c_asx, c_asn)
        self.fusion = nn.Sequential(
            nn.Linear(32 + 16 + 16, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 3)
        )

    def forward(self, x):
        param_feat = self.param_branch(x[:, :30])
        spatial_feat = self.spatial_branch(x[:, 30:32])
        temporal_feat = self.temporal_branch(x[:, 32:33])

        combined = torch.cat([param_feat, spatial_feat, temporal_feat], dim=1)
        output = self.fusion(combined)
        return output

print("  Three-branch architecture created")

# ============================================================================
# 3. Train Deterministic Model
# ============================================================================
print("\n[3/7] Training deterministic model...")

model_det = ThreeBranchNN(dropout_rate=0.0)
optimizer = optim.Adam(model_det.parameters(), lr=0.001)
criterion = nn.MSELoss()

# Simple training loop
epochs = 50
for epoch in range(epochs):
    model_det.train()
    optimizer.zero_grad()
    outputs = model_det(X_train_t)
    loss = criterion(outputs, y_train_t)
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f"  Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")

# Evaluate
model_det.eval()
with torch.no_grad():
    y_pred_det = model_det(X_test_t).numpy()
    mse_det = np.mean((y_pred_det - y_test_scaled)**2)
    r2_det = 1 - mse_det / np.var(y_test_scaled)
    print(f"  Test R2: {r2_det:.4f}")

# ============================================================================
# 4. Train MC Dropout Model
# ============================================================================
print("\n[4/7] Training MC Dropout model...")

model_mcd = ThreeBranchNN(dropout_rate=0.2)
optimizer = optim.Adam(model_mcd.parameters(), lr=0.001)

# Training
for epoch in range(epochs):
    model_mcd.train()
    optimizer.zero_grad()
    outputs = model_mcd(X_train_t)
    loss = criterion(outputs, y_train_t)
    loss.backward()
    optimizer.step()

# MC Dropout inference (keep dropout active)
def mc_dropout_predict(model, x, n_samples=50):
    model.train()  # Keep dropout active
    predictions = []
    with torch.no_grad():
        for _ in range(n_samples):
            pred = model(x).numpy()
            predictions.append(pred)
    predictions = np.array(predictions)
    mean = predictions.mean(axis=0)
    std = predictions.std(axis=0)
    return mean, std

y_pred_mcd, y_std_mcd = mc_dropout_predict(model_mcd, X_test_t, n_samples=50)
mse_mcd = np.mean((y_pred_mcd - y_test_scaled)**2)
r2_mcd = 1 - mse_mcd / np.var(y_test_scaled)
print(f"  Test R2: {r2_mcd:.4f}")
print(f"  Mean uncertainty: {y_std_mcd.mean():.4f}")

# ============================================================================
# 5. Train Deep Ensemble (4 models for demo)
# ============================================================================
print("\n[5/7] Training Deep Ensemble (4 models)...")

ensemble_models = []
n_ensemble = 4

for i in range(n_ensemble):
    print(f"  Training model {i+1}/{n_ensemble}...")
    model = ThreeBranchNN(dropout_rate=0.1)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Train with different initialization
    torch.manual_seed(42 + i)
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train_t)
        loss = criterion(outputs, y_train_t)
        loss.backward()
        optimizer.step()

    ensemble_models.append(model)

# Ensemble prediction
def ensemble_predict(models, x):
    predictions = []
    for model in models:
        model.eval()
        with torch.no_grad():
            pred = model(x).numpy()
            predictions.append(pred)
    predictions = np.array(predictions)
    mean = predictions.mean(axis=0)
    std = predictions.std(axis=0)
    return mean, std

y_pred_ens, y_std_ens = ensemble_predict(ensemble_models, X_test_t)
mse_ens = np.mean((y_pred_ens - y_test_scaled)**2)
r2_ens = 1 - mse_ens / np.var(y_test_scaled)
print(f"  Ensemble R2: {r2_ens:.4f}")
print(f"  Mean uncertainty: {y_std_ens.mean():.4f}")

# ============================================================================
# 6. Temperature Scaling (Simplified)
# ============================================================================
print("\n[6/7] Applying temperature scaling...")

# Simple temperature scaling
temperature = 1.2  # Simplified, normally optimized
y_std_ens_calibrated = y_std_ens * temperature
print(f"  Temperature: {temperature:.2f}")
print(f"  Calibrated uncertainty: {y_std_ens_calibrated.mean():.4f}")

# ============================================================================
# 7. SHAP Analysis (Simplified)
# ============================================================================
print("\n[7/7] Computing feature importance (simplified SHAP)...")

# Simplified feature importance using gradient-based method
model_det.eval()
X_test_t.requires_grad = True
outputs = model_det(X_test_t)
outputs.sum().backward()
importance = X_test_t.grad.abs().mean(dim=0).numpy()

# Top 10 features
top_indices = importance.argsort()[-10:][::-1]
feature_names = [f"Param_{i+1}" if i < 30 else
                 ("r" if i == 30 else ("z" if i == 31 else "t"))
                 for i in range(33)]

print("  Top 10 important features:")
for idx in top_indices:
    print(f"    {feature_names[idx]}: {importance[idx]:.4f}")

# ============================================================================
# 8. Visualization
# ============================================================================
print("\nGenerating visualizations...")

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# (a) Prediction comparison
ax = axes[0, 0]
ax.scatter(y_test_scaled[:, 0], y_pred_ens[:, 0], alpha=0.5, s=20)
ax.plot([y_test_scaled[:, 0].min(), y_test_scaled[:, 0].max()],
        [y_test_scaled[:, 0].min(), y_test_scaled[:, 0].max()], 'r--')
ax.set_xlabel('True c_a (scaled)')
ax.set_ylabel('Predicted c_a (scaled)')
ax.set_title(f'(a) Ensemble Prediction (R2={r2_ens:.3f})')
ax.grid(True, alpha=0.3)

# (b) Uncertainty vs error
ax = axes[0, 1]
errors = np.abs(y_pred_ens[:, 0] - y_test_scaled[:, 0])
ax.scatter(y_std_ens_calibrated[:, 0], errors, alpha=0.5, s=20)
ax.set_xlabel('Predicted uncertainty (calibrated)')
ax.set_ylabel('Absolute error')
ax.set_title('(b) Uncertainty vs Error')
ax.grid(True, alpha=0.3)

# (c) Feature importance
ax = axes[1, 0]
top_10_names = [feature_names[i] for i in top_indices]
top_10_values = importance[top_indices]
ax.barh(range(10), top_10_values)
ax.set_yticks(range(10))
ax.set_yticklabels(top_10_names)
ax.set_xlabel('Importance')
ax.set_title('(c) Top 10 Feature Importance')
ax.grid(True, alpha=0.3, axis='x')

# (d) Model comparison
ax = axes[1, 1]
models = ['Deterministic', 'MC Dropout', 'Deep Ensemble']
r2_scores = [r2_det, r2_mcd, r2_ens]
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
ax.bar(models, r2_scores, color=colors, alpha=0.7)
ax.set_ylabel('R2 Score')
ax.set_title('(d) Model Performance Comparison')
ax.set_ylim([0, 1])
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('demo_results.png', dpi=300, bbox_inches='tight')
print("  Saved: demo_results.png")

# ============================================================================
# Summary
# ============================================================================
print("\n" + "="*60)
print("DEMO COMPLETED")
print("="*60)
print(f"Deterministic Model R2: {r2_det:.4f}")
print(f"MC Dropout Model R2:    {r2_mcd:.4f}")
print(f"Deep Ensemble R2:       {r2_ens:.4f}")
print(f"Mean Uncertainty:       {y_std_ens_calibrated.mean():.4f}")
print("\nNote: This is a simplified demo with synthetic data.")
print("For complete dataset and COMSOL model, contact: qupengfeiyt@163.com")
print("="*60)
