import matplotlib.pyplot as plt
import numpy as np

models = ['Your Prototype', 'Literature Avg', 'Manual Baseline']
disease = [97.0, 94.5, 60]
water = [99.3, 95.0, 70]
feed_r2 = [93, 90, 65]  # R² *100 for viz

x = np.arange(len(models))
width = 0.25

fig, ax = plt.subplots(figsize=(12, 6), dpi=300)
ax.bar(x - width, disease, width, label='Disease Acc %', alpha=0.8, color='coral')
ax.bar(x, water, width, label='Water Acc %', alpha=0.8, color='lightgreen')
ax.bar(x + width, feed_r2, width, label='Feed R² %', alpha=0.8, color='skyblue')

ax.set_xlabel('Approach')
ax.set_ylabel('Performance (%)')
ax.set_title('Precision Fish Farm: Model Performance Comparison')
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/plots/FIG4_1_performance_comparison.png', dpi=300, bbox_inches='tight')
plt.show()
print("✅ FIG4_1_performance_comparison.png saved!")
