# debug_model.py
from src.water_analysis import WaterQualityAnalyzer
import pandas as pd
import numpy as np

analyzer = WaterQualityAnalyzer()
print("Model features:", analyzer.feature_columns)

# Load raw data
df = pd.read_excel("data/AWD.xlsx")  # Your dataset
print("\nDataset shape:", df.shape)
print("Dataset columns:", df.columns.tolist())
print("\nExcellent samples (0):")
print(df[df['Water Quality']==0].describe())

# Test single excellent row
excellent_row = df[df['Water Quality']==0].iloc[0]
print("\nTesting first Excellent row:")
print(excellent_row)
quality, conf, probs = analyzer.predict_quality(excellent_row.to_dict())
print(f"Result: {quality}")
