# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Paths setup
import os

# Set paths to the dataset inside Google Drive
base_path = "/content/drive/My Drive/vit_patient_data"
control_path = os.path.join(base_path, "control_sampled")
sle_path = os.path.join(base_path, "aggregated_sle_sampled")

print("Control Path:", control_path)
print("SLE Path:", sle_path)


# =======================================================
# Import libraries
# =======================================================
import os
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from transformers import ViTForImageClassification


# =======================================================
# Image settings
# =======================================================
IMG_SIZE = 224   # ViT requires 224x224 images
PATCH_SIZE = 16  # ViT typically uses 16x16 patches


# =======================================================
# Convert Tabular Data to Image
# =======================================================
def tabular_to_image(data_row):
    """Convert a row of numerical data into a grayscale heatmap image."""
    img = np.array(data_row, dtype=np.float32).reshape(1, -1)  # Convert row to 1-row matrix
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))  # Resize to ViT size
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)  # Normalize
    img = img.astype(np.uint8)
    return img


def load_data(folder_path, label):
    images, labels = [], []
    for file in os.listdir(folder_path):
        if file.endswith(".csv"):
            df = pd.read_csv(os.path.join(folder_path, file), delimiter=",")  # Adjust delimiter if needed
            df = df.dropna()  # Remove empty rows
            for _, row in df.iterrows():
                img = tabular_to_image(row[:-1].values)  # Ensure proper NumPy array conversion
                if img is not None and img.size > 0:  # Check if image is valid
                    images.append(img)
                    labels.append(label)
    return images, labels


# =======================================================
# Load control (0) and SLE patients (1)
# =======================================================
control_images, control_labels = load_data(control_path, label=0)
sle_images, sle_labels = load_data(sle_path, label=1)


# =======================================================
# Combine datasets
# =======================================================
all_images = control_images + sle_images
all_labels = control_labels + sle_labels


# =======================================================
# Convert to PyTorch Tensors
# =======================================================
transform = transforms.Compose([
    transforms.ToPILImage(), # converts to a PIL image (Python Imaging Library format)
    transforms.Resize((IMG_SIZE, IMG_SIZE)), 
    transforms.Grayscale(num_output_channels=3),  # Convert to 3 channels -> because ViT expect 3 channel input
    transforms.ToTensor(), # Converts PIL image → PyTorch tensor.
])


# =======================================================
# Custom Dataset Class
# =======================================================
class TabularImageDataset(Dataset):  # so we can load our tabular-as-image data
    def __init__(self, images, labels, transform):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.transform(self.images[idx])
        label = torch.tensor(self.labels[idx], dtype=torch.long) # taking label and converting to pytorch tensor
        return img, label


# =======================================================
# Split dataset
# =======================================================
dataset = TabularImageDataset(all_images, all_labels, transform)
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)


# =======================================================
# Load Pretrained ViT Model
# =======================================================
model = ViTForImageClassification.from_pretrained("google/vit-base-patch16-224")
model.classifier = nn.Linear(model.config.hidden_size, 2)  # Update classifier for 2 classes
optimizer = optim.AdamW(model.parameters(), lr=2e-5) # Uses AdamW optimizer (Adam with weight decay, good for transformers)
loss_fn = nn.CrossEntropyLoss()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # Chooses GPU if available, else CPU.
model.to(device) # Moves model parameters to that device.


# =======================================================
# Training with Mixed Precision
# =======================================================
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from torch.cuda.amp import GradScaler, autocast  # for mixed precision

# Enable mixed precision if using CUDA
scaler = GradScaler() if torch.cuda.is_available() else None # helps train in mixed precision (float16 + float32)


# Optimized training function
def train_model(model, train_loader, epochs=2):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device) # Moves both images and labels to the same device as the model (cuda if available).
            optimizer.zero_grad() # Clears old gradients stored in the model parameters. Otherwise gradient will accumulate across batches

            # Use mixed precision
            with autocast(enabled=(scaler is not None)): # autocast -> runs operations in lower precision (float16) if scaler is enabled (GPU).
                outputs = model(imgs).logits # forward pass -> predictions for the batch.
                loss = loss_fn(outputs, labels)

            if scaler: # GPU
                scaler.scale(loss).backward() # ? scales loss before backprop to avoid float16 underflow.
                scaler.step(optimizer) # optimizer update with scaled gradients
                scaler.update() # adjusts scaling factor for next iteration.
            else: # CPU
                loss.backward() # backpropagate normally.
                optimizer.step() # update weights.

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}")

# Enhanced evaluation with metrics
def evaluate_model(model, test_loader):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device) # put image and lables to the device being used -> CPU or GPU
            outputs = model(imgs).logits # just the forward pass through your Vision Transformer model
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds)
    rec = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)

    print("\n📊 Evaluation Metrics:")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print("\nClassification Report:\n", classification_report(all_labels, all_preds))


# Calling functions
train_model(model, train_loader, epochs=2)
evaluate_model(model, test_loader)
