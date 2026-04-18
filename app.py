import streamlit as st
import torch
from PIL import Image
import torchvision.transforms as transforms
import numpy as np
import joblib
from src.model import build_model  # Your ResNet18
from src.water_analysis import WaterQualityAnalyzer
from src.feed_optimizer import FeedOptimizer

# Page config - FIXED layout
st.set_page_config(
    page_title="Fish Farm AI", 
    page_icon="🐟", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS - Smaller images + better spacing
st.markdown("""
<style>
    .main-header {font-size: 2.5rem !important;}
    .image-container img {max-height: 300px !important; width: auto;}
    .metric-card {background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);}
    .stButton > button {width: 100%; height: 3em;}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("# Precision Fish Farm Dashboard")
st.markdown("**Disease Detection *97%* | Water *99.3%* | Feed *93% R²***")

# Sidebar metrics
st.sidebar.title(" Performance")
st.sidebar.metric(" Disease", "97.0%")
st.sidebar.metric(" Water", "99.3%") 
st.sidebar.metric(" Feed", "93.0% R²")

# 3 Tabs
tab1, tab2, tab3 = st.tabs([" Fish Disease", " Water", " Feed"])

# ============================================================================
# TAB 1: DISEASE - FIXED IMAGE + REAL PREDICTION
# ============================================================================
with tab1:
    st.header("🦈 Fish Disease Detection (97%)")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "📤 Upload Fish Photo", 
        type=['jpg', 'png', 'jpeg'],
        help="Smartphone photo OK - 97% accuracy"
    )
    
    if uploaded_file is not None:
        # Load and display image - FIXED SIZE
        image = Image.open(uploaded_file)
        
        col1, col2 = st.columns([1, 2])
        with col1:
            st.image(image, caption="📸 Fish Photo", 
                    use_container_width=True, 
                    output_format='PNG')
        
        with col2:
            if st.button(" **Analyze Disease**", type="primary"):
                with st.spinner("AI analyzing (ResNet18 97%)..."):
                    # REAL MODEL INFERENCE
                    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    
                    # Load your trained model
                    model = build_model(7).to(device)
                    model.load_state_dict(torch.load("outputs/models/best_model.pth", 
                                                   map_location=device))
                    model.eval()
                    
                    # Preprocess image
                    transform = transforms.Compose([
                        transforms.Resize((224, 224)),
                        transforms.ToTensor(),
                        transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
                    ])
                    
                    # Predict
                    img_tensor = transform(image).unsqueeze(0).to(device)
                    with torch.no_grad():
                        outputs = model(img_tensor)
                        probs = torch.softmax(outputs, 1)[0].cpu().numpy()
                    
                    # Classes (your 7 classes)
                    class_names = [
                        'Bacterial Red disease',
                        'Bacterial diseases - Aeromoniasis', 
                        'Bacterial gill disease',
                        'Fungal diseases Saprolegniasis',
                        'Healthy Fish',
                        'Parasitic diseases',
                        'Viral diseases White tail disease'
                    ]
                    
                    # Top prediction
                    pred_idx = np.argmax(probs)
                    confidence = probs[pred_idx]
                    
                    # Top 3
                    top3_idx = np.argsort(probs)[-3:][::-1]
                    
                    # Results
                    st.markdown("### **Prediction Results**")
                    
                    col_a, col_b = st.columns([3, 1])
                    with col_a:
                        if confidence > 0.9:
                            st.success(f"**{class_names[pred_idx]}**")
                        elif confidence > 0.7:
                            st.warning(f"**{class_names[pred_idx]}**")
                        else:
                            st.error(f"**{class_names[pred_idx]}**")
                    
                    with col_b:
                        st.metric("Confidence", f"{confidence:.1%}")
                    
                    # Top 3 probabilities
                    st.markdown("**Top 3 Predictions:**")
                    for i, idx in enumerate(top3_idx):
                        st.progress(probs[idx])
                        st.caption(f"{i+1}. {class_names[idx]}: {probs[idx]:.1%}")
                    
                    st.balloons()

# ============================================================================
# TAB 2: WATER QUALITY
# ============================================================================
with tab2:
    st.header(" Water Quality Analysis (99.3%)")
    
    col1, col2, col3, col4 = st.columns(4)
    pH = col1.number_input("**pH**", 0.0, 14.0, 7.2)
    DO = col2.number_input("**DO (mg/L)**", 0.0, 20.0, 6.0)
    temp = col3.number_input("**Temperature (°C)**", 0.0, 50.0, 28.0)
    ammonia = col4.number_input("**Ammonia (mg/L)**", 0.0, 5.0, 0.02)
    
    if st.button("**Analyze Water**", type="primary"):
        analyzer = WaterQualityAnalyzer()
        params = {
            'pH': pH,
            'DO(mg/L)': DO, 
            'Temp': temp,
            'Ammonia (mg L-1 )': ammonia
        }
        quality, conf, probs = analyzer.predict_quality(params)
        advice = analyzer.get_advice(params)
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"### **{quality}**")
            st.metric("AI Confidence", f"{conf:.1%}")
        with col2:
            st.metric("🟢 Excellent", f"{probs[0]:.0%}")
            st.metric("🟡 Good", f"{probs[1]:.0%}")
            st.metric("🔴 Poor", f"{probs[2]:.0%}")
        
        st.subheader("👨‍🌾 Action Items:")
        for item in advice:
            st.info(item)

# ============================================================================
# TAB 3: FEED OPTIMIZER
# ============================================================================
with tab3:
    st.header(" Rabbitfish Feed Optimizer (93% R²)")
    
    col1, col2, col3 = st.columns(3)
    biomass = col1.number_input("**Biomass (kg)**", 100, 10000, 500)
    days = col2.number_input("**Days Cultured**", 30, 180, 99)
    temp = col3.number_input("**Water Temp (°C)**", 20, 35, 28)
    
    if st.button(" **Optimal Feed Amount**", type="primary"):
        optimizer = FeedOptimizer()
        result = optimizer.recommend_feed(biomass_kg=biomass, days=days, water_temp=temp)
        
        col1, col2, col3 = st.columns(3)
        col1.metric("**Daily Feed**", f"{result['daily_feed_kg']} **kg**")
        col2.metric("**% Body Weight**", f"{result['feed_rate_percent']}%")
        col3.metric("**Pred FCR**", result['predicted_fcr'])
        
        st.markdown("**Rabbitfish Benchmarks:** T1=5.60 | T2=3.42")
        for advice in result['advice']:
            st.info(advice)

# Footer
st.markdown("---")
st.markdown("*MSc Big Data Analytics | 24251309 | Kezia Sheen*")
