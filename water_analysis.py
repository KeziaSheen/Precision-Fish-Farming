import os
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from torchvision.models import resnet18
from src.water_analysis import WaterQualityAnalyzer
from src.feed_optimizer import FeedOptimizer

st.set_page_config(page_title="Aquaculture System", layout="centered")
st.title("Precision Aquaculture System")

tab1, tab2, tab3 = st.tabs(["Disease Detection", "Water Quality", "Feed Optimization"])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — DISEASE DETECTION
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    st.header("Fish Disease Detection")

    uploaded_file = st.file_uploader("Upload a fish image", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", width=300)

        if st.button("Run Diagnosis", key="disease_btn"):
            with st.spinner("Analyzing..."):

                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

                model = resnet18(pretrained=False)
                model.fc = nn.Sequential(
                    nn.Dropout(0.3),
                    nn.Linear(model.fc.in_features, 7)
                )
                model = model.to(device)

                model_path = "outputs/models/best_model.pth"
                if os.path.exists(model_path):
                    model.load_state_dict(torch.load(model_path, map_location=device))
                    st.success("Loaded trained model (97% accuracy)")
                else:
                    st.warning("Model file not found — showing demo predictions")

                model.eval()

                transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406],
                                         [0.229, 0.224, 0.225])
                ])

                img_tensor = transform(image).unsqueeze(0).to(device)
                with torch.no_grad():
                    probs = torch.softmax(model(img_tensor), dim=1)[0].cpu().numpy()

                class_names = [
                    "Bacterial Red Disease", "Aeromoniasis", "Bacterial Gill Disease",
                    "Fungal Saprolegniasis", "Healthy", "Parasitic", "Viral White Tail"
                ]

                pred_idx   = int(np.argmax(probs))
                confidence = float(probs[pred_idx])

                st.subheader("Result")
                if confidence > 0.90:
                    st.success(f"**{class_names[pred_idx]}** — {confidence:.1%} confidence")
                else:
                    st.warning(f"**{class_names[pred_idx]}** — {confidence:.1%} confidence")

                st.subheader("Top 3 Predictions")
                for idx in np.argsort(probs)[-3:][::-1]:
                    st.write(f"- {class_names[idx]}: {probs[idx]:.1%}")
                    st.progress(float(probs[idx]))

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — WATER QUALITY
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.header("Water Quality Analyzer")

    col1, col2 = st.columns(2)

    temp       = col1.number_input("Temperature (°C)",    20.0,  35.0,  24.9,  step=0.1,  key="wq_temp")
    turbidity  = col1.number_input("Turbidity (cm)",      20.0, 100.0,  54.5,  step=0.5,  key="wq_turb")
    do_val     = col1.number_input("DO (mg/L)",            2.0,  10.0,   4.0,  step=0.1,  key="wq_do")
    bod        = col1.number_input("BOD (mg/L)",           0.5,   5.0,   1.5,  step=0.1,  key="wq_bod")
    co2        = col1.number_input("CO2 (mg/L)",           5.0,  30.0,  15.0,  step=0.5,  key="wq_co2")
    ph         = col1.number_input("pH",                   6.0,   9.0,   7.5,  step=0.1,  key="wq_ph")

    alkalinity = col2.number_input("Alkalinity (mg/L)",   50.0, 200.0, 100.0,  step=5.0,  key="wq_alk")
    ammonia    = col2.number_input("Ammonia (mg/L)",        0.0,   2.0,   0.01, step=0.01, key="wq_amm")
    hardness   = col2.number_input("Hardness (mg/L)",      50.0, 300.0, 150.0,  step=5.0,  key="wq_hard")
    tds        = col2.number_input("TDS (ppm)",           100.0,1000.0, 400.0, step=10.0,  key="wq_tds")
    nitrite    = col2.number_input("Nitrite (mg/L)",        0.0,   1.0,   0.05, step=0.01, key="wq_nit")
    phosphate  = col2.number_input("Phosphate (mg/L)",      0.0,   2.0,   0.3,  step=0.05, key="wq_phos")

    water_params = {
        'Temp':                  temp,
        'Turbidity (cm)':        turbidity,
        'DO(mg/L)':              do_val,
        'BOD (mg/L)':            bod,
        'CO2':                   co2,
        'pH`':                   ph,
        'Alkalinity (mg L-1 )':  alkalinity,
        'Ammonia (mg L-1 )':     ammonia,
        'Hardness (mg L-1 )':    hardness,
        'TDS (mg L-1)':          tds,
        'Nitrite (mg L-1)':      nitrite,
        'Phosphate (mg L-1)':    phosphate,
    }

    if st.button("Analyze Water Quality", key="wq_btn"):
        with st.spinner("Running analysis..."):
            analyzer = WaterQualityAnalyzer()
            quality, confidence, probabilities = analyzer.predict_quality(water_params)

        status_fn = {"Excellent": st.success, "Good": st.info,
                     "Poor": st.warning}.get(quality, st.error)
        status_fn(f"**Water Quality: {quality}** — {confidence:.1%} confidence")

        prob_list  = list(probabilities)
        all_labels = ["Excellent", "Good", "Poor", "Critical"]
        labels     = all_labels[:len(prob_list)]
        st.bar_chart(pd.DataFrame({"Probability": prob_list}, index=labels))

        issues = analyzer.get_top_issues(water_params)
        if issues:
            st.subheader("Parameters Needing Attention")
            for param, info in issues.items():
                st.metric(label=param,
                          value=f"{info['value']:.2f}",
                          delta=f"{info['delta']:.3f}")
        else:
            st.success("All measured parameters are within optimal range.")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — FEED OPTIMIZATION
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.header("Feed Optimization")

    col1, col2 = st.columns(2)

    fish_weight  = col1.number_input("Avg Fish Weight (g)",    10.0, 2000.0, 250.0, step=10.0, key="fo_wt")
    fish_count   = col1.number_input("Fish Count",            100,  100000,  5000,  step=100,  key="fo_cnt")
    water_temp   = col1.number_input("Water Temperature (°C)", 20.0,  35.0,  26.0,  step=0.1,  key="fo_tmp")
    do_level     = col1.number_input("DO Level (mg/L)",         2.0,  10.0,   5.0,  step=0.1,  key="fo_do")

    species      = col2.selectbox("Fish Species",  ["Catla", "Rohu", "Mrigal", "Tilapia", "Other"], key="fo_sp")
    feed_type    = col2.selectbox("Feed Type",     ["Pellet", "Floating", "Sinking", "Natural"],    key="fo_ft")
    growth_stage = col2.selectbox("Growth Stage",  ["Fingerling", "Juvenile", "Sub-adult", "Adult"],key="fo_gs")
    feed_freq    = col2.number_input("Feedings per Day", 1, 6, 3, step=1, key="fo_fr")

    feed_params = {
        "fish_weight":       fish_weight,
        "fish_count":        fish_count,
        "water_temp":        water_temp,
        "do_level":          do_level,
        "fish_species":      species,
        "feed_type":         feed_type,
        "growth_stage":      growth_stage,
        "feeding_frequency": feed_freq,
    }

    if st.button("Optimize Feed", key="fo_btn"):
        with st.spinner("Calculating..."):
            optimizer = FeedOptimizer()
            result    = optimizer.optimize(feed_params)

        daily_feed = result.get("daily_feed_kg", "N/A")
        st.success(f"**Recommended Daily Feed: {daily_feed} kg**")

        if result.get("fcr"):
            st.metric("Feed Conversion Ratio (FCR)", f"{result['fcr']:.2f}")

        schedule = result.get("schedule", [])
        if schedule:
            st.subheader("Feed Schedule")
            st.dataframe(pd.DataFrame(schedule), use_container_width=True)

        recommendations = result.get("recommendations", [])
        if recommendations:
            st.subheader("Recommendations")
            for rec in recommendations:
                st.info(rec)