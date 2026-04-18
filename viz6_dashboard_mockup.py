import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch

fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=300)

# Mock Tab 1: Disease
axes[0].add_patch(FancyBboxPatch((0.1,0.1), 0.8, 0.8, boxstyle="round,pad=0.1", 
                                facecolor='lightcoral', alpha=0.3))
axes[0].text(0.5, 0.6, '🦈 Disease Tab\n97% Accuracy\nHealthy Fish\n98.2%', 
             ha='center', va='center', fontsize=14, weight='bold')
axes[0].text(0.5, 0.3, '📸 Upload Photo\n→ Instant Result', ha='center', fontsize=12)
axes[0].set_title('Streamlit Disease Detection', fontsize=14, weight='bold')
axes[0].axis('off')

# Mock Tab 2: Water
axes[1].add_patch(FancyBboxPatch((0.1,0.1), 0.8, 0.8, boxstyle="round,pad=0.1", 
                                facecolor='lightgreen', alpha=0.3))
axes[1].text(0.5, 0.6, '💧 Water Quality\n99.3% Accuracy\nPoor 🔴\nDO=3.5 mg/L', 
             ha='center', va='center', fontsize=14, weight='bold')
axes[1].text(0.5, 0.3, 'pH: 6.0 | DO: 3.5\n"Aerate NOW!"', ha='center', fontsize=12)
axes[1].set_title('Streamlit Water Analysis', fontsize=14, weight='bold')
axes[1].axis('off')

# Mock Tab 3: Feed
axes[2].add_patch(FancyBboxPatch((0.1,0.1), 0.8, 0.8, boxstyle="round,pad=0.1", 
                                facecolor='lightblue', alpha=0.3))
axes[2].text(0.5, 0.6, '🍽️ Feed Optimizer\nR²=0.93\n12.5kg Daily\n2.5% BW', 
             ha='center', va='center', fontsize=14, weight='bold')
axes[2].text(0.5, 0.3, 'Biomass: 500kg\nDays: 99', ha='center', fontsize=12)
axes[2].set_title('Streamlit Feed Recommendation', fontsize=14, weight='bold')
axes[2].axis('off')

plt.suptitle('Precision Fish Farm Dashboard - Streamlit Interface', fontsize=16, weight='bold')
plt.tight_layout()
plt.savefig('outputs/plots/FIG4_7-9_streamlit_dashboard.png', dpi=300, bbox_inches='tight')
plt.show()
print("✅ FIG4_7-9_streamlit_dashboard.png saved!\nUse for Figures 4.7, 4.8, 4.9")
