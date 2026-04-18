import torch
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import os

from model import build_model

# GPU setup
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class_names = [
    'Bacterial Red disease', 
    'Bacterial diseases - Aeromoniasis', 
    'Bacterial gill disease', 
    'Fungal diseases Saprolegniasis', 
    'Healthy Fish', 
    'Parasitic diseases', 
    'Viral diseases White tail disease'
]

def predict_single_image(image_path):
    """Predict disease from single image"""
    # Load model (FIXED warning)
    model = build_model(7).to(DEVICE)
    checkpoint = torch.load("outputs/models/best_model.pth", 
                          map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint)
    model.eval()
    
    # Image preprocessing
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load and predict
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()
        pred_id = torch.argmax(outputs, dim=1).item()
        confidence = probs[pred_id]
    
    # Results
    print(f"🦈 IMAGE: {os.path.basename(image_path)}")
    print(f"✅ Prediction: **{class_names[pred_id]}**")
    print(f"🎯 Confidence: {confidence:.2%}")
    print("\nTop 3 predictions:")
    top3_idx = probs.argsort()[-3:][::-1]
    for i, idx in enumerate(top3_idx):
        print(f"  {i+1}. {class_names[idx]}: {probs[idx]:.2%}")
    
    # Show image + prediction
    plt.figure(figsize=(8, 6))
    plt.imshow(image)
    plt.title(f"Predicted: {class_names[pred_id]}\nConfidence: {confidence:.2%}", fontsize=16)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig("outputs/plots/prediction_demo.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    return class_names[pred_id], confidence

if __name__ == "__main__":
    # Use image from YOUR dataset
    image_path = "test_image.jpg"  # Put image here OR:
    # image_path = "data/test/Healthy_Fish/image_001.jpg"  # Direct path
    
    if not os.path.exists(image_path):
        print("❌ No test_image.jpg found!")
        print("Copy any image from data/test/* to project root as 'test_image.jpg'")
        exit(1)
    
    predict_single_image(image_path)
