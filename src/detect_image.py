"""
Inference script to detect objects in an image using the trained YOLOv8 model.
"""
import os
import argparse
import cv2
import torch
from ultralytics import YOLO

def detect_image(image_path, model_path='models/best.pt', output_dir='outputs/inference'):
    """
    Runs object detection on a single image.
    """
    # Check for CUDA availability
    if not torch.cuda.is_available():
        import sys
        print("\n" + "="*60)
        print("ERROR: CUDA GPU not detected by PyTorch.")
        print("="*60)
        print("Even if you have an NVIDIA GPU, PyTorch might be using the CPU-only version.")
        print("\nFIX: Reinstall PyTorch with CUDA support using this command:")
        print("pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")
        print("="*60 + "\n")
        sys.exit(1)
    
    device = 0
    print(f"Using GPU: {torch.cuda.get_device_name(device)}")

    # Check if model exists, fallback to yolov8n.pt if not
    if not os.path.exists(model_path):
        print(f"Warning: Trained model not found at {model_path}.")
        print("Falling back to pre-trained yolov8n.pt for demonstration purposes.")
        model_path = 'yolov8n.pt'
        
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return

    print(f"Loading model from {model_path}...")
    model = YOLO(model_path)
    
    print(f"Running inference on {image_path}...")
    results = model(image_path, device=device)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Process results
    for i, result in enumerate(results):
        # Plot bounding boxes and labels on the image
        annotated_img = result.plot()
        
        # Save the annotated image
        filename = os.path.basename(image_path)
        output_path = os.path.join(output_dir, f"detected_{filename}")
        cv2.imwrite(output_path, annotated_img)
        print(f"Saved annotated image to {output_path}")
        
        # Display the image (if not running in headless environment like Docker)
        if not os.environ.get('DOCKER_ENV'):
            cv2.imshow("Drone Object Detection", annotated_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run YOLOv8 object detection on an image.")
    parser.add_argument("image", type=str, help="Path to the input image.")
    parser.add_argument("--model", type=str, default="models/best.pt", help="Path to the trained model.")
    parser.add_argument("--output", type=str, default="outputs/inference", help="Directory to save the output.")
    
    args = parser.parse_args()
    detect_image(args.image, args.model, args.output)
