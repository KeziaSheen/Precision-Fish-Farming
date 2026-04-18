import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import numpy as np

# Load your water model
model = joblib.load('outputs/models/water_model.pkl')
features = joblib.load('outputs/models/water_features.pkl')

# Feature importances
importances = model.feature_importances_
indices = np.argsort(importances)[::-1][:10]  # Top 10

plt.figure(figsize=(12, 6), dpi=300)
sns.barplot(x=importances[indices], y=[features[i] for i in indices], palette='viridis')
plt.title('Top 10 Water Quality Feature Importances\n(Random Forest 99.3% Accuracy)', fontsize=14)
plt.xlabel('Importance Score')
plt.ylabel('Features')
plt.tight_layout()
plt.savefig('outputs/plots/FIG4_4_water_features.png', dpi=300, bbox_inches='tight')
plt.show()
print("✅ FIG4_4_water_features.png saved!")
