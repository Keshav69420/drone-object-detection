"""
Training script for YOLOv8 on the VisDrone dataset.
This script trains the model and saves the best weights.
"""
import os
import torch
from ultralytics import YOLO

def train_model():
    """
    Trains the YOLOv8 model on the VisDrone dataset.
    """
    # Check for CUDA availability
    if not torch.cuda.is_available():
        import sys
        print("\n" + "="*60)
        print("ERROR: CUDA GPU not detected by PyTorch.")
        print("="*60)
        print(f"Detected GPU: {torch.cuda.is_available() == False} (PyTorch sees 0 GPUs)")
        print("\nEven if you have an NVIDIA GPU (like your RTX 3070 Ti), PyTorch might")
        print("be using the CPU-only version.")
        print("\nFIX: Reinstall PyTorch with CUDA support using this command:")
        print("pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")
        print("="*60 + "\n")
        sys.exit(1)
    
    device = 0
    print(f"Using GPU: {torch.cuda.get_device_name(device)}")
    print("Initializing YOLOv8 training...")
    
    # Load a pre-trained YOLOv8 nano model
    model = YOLO('yolov8n.pt')
    
    # Define training parameters
    # We use the built-in VisDrone.yaml which will auto-download the dataset if not present
    dataset_yaml = 'VisDrone.yaml'
    epochs = 10
    batch_size = 16
    img_size = 640
    
    print(f"Training configuration:")
    print(f"- Model: yolov8n.pt")
    print(f"- Dataset: {dataset_yaml}")
    print(f"- Epochs: {epochs}")
    print(f"- Batch Size: {batch_size}")
    print(f"- Image Size: {img_size}")
    print(f"- Device: {device}")
    
    # Train the model
    results = model.train(
        data=dataset_yaml,
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        project='outputs',
        name='drone_detection',
        exist_ok=True,
        device=device
    )
    
    print("Training completed successfully!")
    
    # Save the best model to the models directory
    os.makedirs('models', exist_ok=True)
    best_model_path = 'outputs/drone_detection/weights/best.pt'
    
    if os.path.exists(best_model_path):
        import shutil
        shutil.copy(best_model_path, 'models/best.pt')
        print(f"Best model saved to: models/best.pt")
    else:
        print(f"Warning: Could not find best model at {best_model_path}")

if __name__ == "__main__":
    train_model()
