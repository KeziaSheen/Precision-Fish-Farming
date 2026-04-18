from src.water_analysis import WaterQualityAnalyzer
import numpy as np

analyzer = WaterQualityAnalyzer()

# Test perfect range
perfect_params = {
    'pH': 7.0, 'DO(mg/L)': 6.8, 'Temp': 27.5, 'Turbidity (cm)': 8.0,
    'BOD (mg/L)': 2.0, 'CO2': 12.0, 'pH`': 7.0,
    'Alkalinity (mg L-1 )': 100.0, 'Hardness (mg L-1 )': 70.0,
    'Calcium (mg L-1 )': 20.0, 'Ammonia (mg L-1 )': 0.0,
    'Nitrite (mg L-1 )': 0.0, 'Phosphorus (mg L-1 )': 0.2,
    'H2S (mg L-1 )': 0.0, 'Plankton (No. L-1)': 1000.0
}

quality, conf, probs = analyzer.predict_quality(perfect_params)
print(f"Perfect inputs → {quality} ({conf:.1%})")
print(f"Probs: Excellent={probs[0]:.1%}, Good={probs[1]:.1%}, Poor={probs[2]:.1%}")

# Binary search for thresholds
for do in [6.0, 6.5, 7.0, 7.5]:
    test_params = perfect_params.copy()
    test_params['DO(mg/L)'] = do
    q, c, p = analyzer.predict_quality(test_params)
    print(f"DO={do} → {q}")
