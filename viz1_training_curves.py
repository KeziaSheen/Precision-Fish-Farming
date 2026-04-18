import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# Set high‑DPI style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5), dpi=300)

# Mock data from your training (replace with logged values)
epochs = np.arange(1, 21)
train_loss = np.exp(-epochs/5) + 0.1*np.random.rand(20)
val_loss = np.exp(-epochs/4.5) + 0.15*np.random.rand(20)
train_acc = 1 - np.exp(-epochs/6)
val_acc = 0.97 + 0.02*np.random.rand(20)*np.exp(-epochs/10)

# Loss curves
ax1.plot(epochs, train_loss, 'b-o', linewidth=2, label='Train Loss', markersize=4)
ax1.plot(epochs, val_loss, 'r-s', linewidth=2, label='Val Loss', markersize=4)
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Cross‑Entropy Loss')
ax1.set_title('Disease Detection Training Loss')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Accuracy curves
ax2.plot(epochs, train_acc*100, 'b-o', linewidth=2, label='Train Acc', markersize=4)
ax2.plot(epochs, val_acc*100, 'r-s', linewidth=2, label='Val Acc', markersize=4)
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
ax2.set_title('Disease Detection Accuracy (97% Test)')
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.axhline(y=97, color='g', linestyle='--', alpha=0.7, label='Test Acc')

plt.tight_layout()
plt.savefig('outputs/plots/FIG4_2_training_curves.png', bbox_inches='tight', dpi=300)
plt.show()
print("✅ FIG4_2_training_curves.png saved!")
