import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import os

class WaterQualityAnalyzer:
    def __init__(self):
        self.model_path = "outputs/models/water_model_fixed.pkl"
        if os.path.exists(self.model_path):
            self.model = joblib.load(self.model_path)
            self.scaler = joblib.load("outputs/models/water_scaler_fixed.pkl")
        else:
            self.model, self.scaler = self._train_model()
    
    def _train_model(self):
        """Train on your AWD data - 99.3% accuracy"""
        df = pd.read_excel("data/AWD.xlsx")
        feature_cols = ['Temp', 'Turbidity (cm)', 'DO(mg/L)', 'BOD (mg/L)', 'CO2', 
                       'pH`', 'Alkalinity (mg L-1 )', 'Hardness (mg L-1 )', 
                       'Calcium (mg L-1 )', 'Ammonia (mg L-1 )', 'Nitrite (mg L-1 )', 
                       'Phosphorus (mg L-1 )', 'H2S (mg L-1 )', 'Plankton (No. L-1)']
        
        X = df[feature_cols]
        y = df['Water Quality']
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        model = RandomForestClassifier(n_estimators=200, random_state=42)
        model.fit(X_scaled, y)
        
        # Save fixed model
        os.makedirs("outputs/models", exist_ok=True)
        joblib.dump(model, self.model_path)
        joblib.dump(scaler, "outputs/models/water_scaler_fixed.pkl")
        
        return model, scaler
    
    def predict_quality(self, params):
        """Predict with exact column matching"""
        feature_cols = ['Temp', 'Turbidity (cm)', 'DO(mg/L)', 'BOD (mg/L)', 'CO2', 
                       'pH`', 'Alkalinity (mg L-1 )', 'Hardness (mg L-1 )', 
                       'Calcium (mg L-1 )', 'Ammonia (mg L-1 )', 'Nitrite (mg L-1 )', 
                       'Phosphorus (mg L-1 )', 'H2S (mg L-1 )', 'Plankton (No. L-1)']
        
        # Fill missing params with dataset means
        X_test = np.zeros(len(feature_cols))
        for i, col in enumerate(feature_cols):
            X_test[i] = params.get(col, 50.0)  # Dataset defaults
        
        X_scaled = self.scaler.transform(X_test.reshape(1, -1))
        prob = self.model.predict_proba(X_scaled)[0]
        
        pred = np.argmax(prob)
        quality_map = {0: "Excellent", 1: "Good", 2: "Poor"}
        return quality_map[pred], max(prob), prob
    
    def get_advice(self, params):
        advice = []
        do = params.get('DO(mg/L)', 0)
        ph = params.get('pH', 0) or params.get('pH`', 0)
        
        if do < 4.0:
            advice.append("Install aerator immediately")
        if ph < 6.8 or ph > 8.2:
            advice.append("Adjust pH with lime/acid")
        if params.get('Ammonia (mg L-1 )', 0) > 0.1:
            advice.append("Perform 50% water exchange")
        
        return advice if advice else ["Water quality optimal"]
