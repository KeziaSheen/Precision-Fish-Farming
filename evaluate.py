import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

from data_prep import get_dataloaders
from model import build_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@torch.no_grad()
def evaluate_test():
    data_dir = "data"
    _, _, test_loader, class_names = get_dataloaders(data_dir)
    
    model = build_model(len(class_names)).to(DEVICE)
    model.load_state_dict(torch.load("outputs/models/best_model.pth", map_location=DEVICE))
    model.eval()
    
    all_preds, all_labels = [], []
    
    print("Testing...")
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        _, preds = outputs.max(1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    print("\nResults:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Test Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("outputs/plots/confusion_matrix.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    evaluate_test()
