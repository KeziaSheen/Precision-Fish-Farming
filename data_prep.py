import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from typing import Tuple, List

IMG_SIZE = 224
BATCH_SIZE = 16  # RTX 3050 friendly (fits in 4GB VRAM)
NUM_WORKERS = 2  # Conservative for laptops

def get_transforms():
    train_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    test_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transforms, test_transforms

def get_dataloaders(data_dir: str, batch_size: int = BATCH_SIZE) -> Tuple:
    train_transforms, test_transforms = get_transforms()
    
    # YOUR exact structure: data/train/ and data/test/
    full_train_dataset = datasets.ImageFolder(f"{data_dir}/train", transform=train_transforms)
    
    # Auto-split: 80% train (1400 imgs), 20% val (350 imgs)
    train_size = int(0.8 * len(full_train_dataset))
    val_size = len(full_train_dataset) - train_size
    train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size])
    val_dataset.dataset.transform = test_transforms  # No augmentation for val
    
    test_dataset = datasets.ImageFolder(f"{data_dir}/test", transform=test_transforms)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                             num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                           num_workers=NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True)
    
    print(f"Dataset sizes - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    print(f"Classes: {full_train_dataset.classes}")
    
    return train_loader, val_loader, test_loader, full_train_dataset.classes
