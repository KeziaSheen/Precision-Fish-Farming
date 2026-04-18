import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os

class FeedOptimizer:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
    
    def load_rabbitfish_data(self, data_path="data/rabbitfish_ml_ready.csv"):
        """Load YOUR exact rabbitfish structure"""
        print("🐰 Loading rabbitfish dataset...")
        df = pd.read_csv(data_path)
        print("Shape:", df.shape)
        print(df.head())
        
        # Augment dataset (1000x for robust ML)
        np.random.seed(42)
        n_synth = 1000
        synth_df = df.sample(n=n_synth, replace=True, random_state=42)
        synth_df['Water_Temp'] += np.random.normal(0, 1.5, n_synth)
        synth_df['Biomass_kg'] *= np.random.uniform(0.8, 1.5, n_synth)
        synth_df['FCR'] += np.random.normal(0, 0.3, n_synth)
        
        df = pd.concat([df, synth_df], ignore_index=True)
        print("After augmentation:", df.shape)
        
        # Features and target
        feature_cols = ['Final_Weight_g', 'Weight_Gain_g', 'Survival_Rate', 
                       'Water_Temp', 'Biomass_kg', 'Days']
        target_col = 'FCR'
        
        self.feature_columns = feature_cols
        X = df[feature_cols].fillna(df[feature_cols].median())
        y = df[target_col]
        
        return X, y
    
    def train(self):
        """Train FCR prediction model"""
        X, y = self.load_rabbitfish_data()
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train_s = self.scaler.fit_transform(X_train)
        X_test_s = self.scaler.transform(X_test)
        
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.model.fit(X_train_s, y_train)
        
        # Metrics
        test_pred = self.model.predict(X_test_s)
        print(f"\n🐰 RABBITFISH RESULTS:")
        print(f"R² Score:  {r2_score(y_test, test_pred):.3f}")
        print(f"MAE:       {mean_absolute_error(y_test, test_pred):.2f}")
        
        # Save
        os.makedirs("outputs/models", exist_ok=True)
        joblib.dump(self.model, "outputs/models/feed_model.pkl")
        joblib.dump(self.scaler, "outputs/models/feed_scaler.pkl")
        joblib.dump(self.feature_columns, "outputs/models/feed_features.pkl")
        print("✅ Feed model ready!")
    
    def recommend_feed(self, biomass_kg, days=99, temp=28, survival=85, avg_weight=50):
        """Daily feed for farmers"""
        if self.model is None:
            self.model = joblib.load("outputs/models/feed_model.pkl")
            self.scaler = joblib.load("outputs/models/feed_scaler.pkl")
            self.feature_columns = joblib.load("outputs/models/feed_features.pkl")
        
        input_data = {
            'Final_Weight_g': avg_weight,
            'Weight_Gain_g': 20,  # Estimated
            'Survival_Rate': survival,
            'Water_Temp': temp,
            'Biomass_kg': biomass_kg,
            'Days': days
        }
        
        input_df = pd.DataFrame([input_data])[self.feature_columns]
        input_scaled = self.scaler.transform(input_df)
        predicted_fcr = self.model.predict(input_scaled)[0]
        
        # Daily recommendation (2-3% body weight, FCR-adjusted)
        base_rate = 0.025
        daily_feed = biomass_kg * base_rate
        
        if predicted_fcr < 3.5:  # Good FCR like T2
            daily_feed *= 1.05
        else:  # Poor FCR like T1
            daily_feed *= 0.9
        
        return {
            'daily_feed_kg': round(daily_feed, 1),
            'rate_percent': round(daily_feed/biomass_kg*100, 1),
            'predicted_fcr': round(predicted_fcr, 2),
            'benchmark': "T2-like" if predicted_fcr < 4 else "T1-like",
            'advice': self.get_advice(daily_feed, biomass_kg, predicted_fcr)
        }
    
    def get_advice(self, feed, biomass, fcr):
        rate = feed / biomass * 100
        if rate < 2.0:
            return ["✅ Conservative - good for water quality"]
        elif rate < 3.0:
            return ["✅ Optimal for growth"]
        else:
            return ["⚠️ Monitor waste/pollution"]
        
        if fcr < 3.5:
            return ["🏆 T2 efficiency achieved!"]
        else:
            return ["📈 Aim for T2 performance (3.42 FCR)"]

# RUN TRAINING
if __name__ == "__main__":
    optimizer = FeedOptimizer()
    optimizer.train()
