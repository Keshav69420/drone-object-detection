"""
Inference script to detect objects in real-time from a webcam using the trained YOLOv8 model.
"""
import os
import argparse
import cv2
import torch
from ultralytics import YOLO

def detect_webcam(camera_id=0, model_path='models/best.pt'):
    """
    Runs real-time object detection on a webcam stream.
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

    if os.environ.get('DOCKER_ENV'):
        print("Warning: Running webcam inference inside Docker may require special device mapping.")
        print("Example: docker run --device=/dev/video0 drone-detector python src/realtime_webcam.py")
        
    # Check if model exists, fallback to yolov8n.pt if not
    if not os.path.exists(model_path):
        print(f"Warning: Trained model not found at {model_path}.")
        print("Falling back to pre-trained yolov8n.pt for demonstration purposes.")
        model_path = 'yolov8n.pt'

    print(f"Loading model from {model_path}...")
    model = YOLO(model_path)
    
    # Open the webcam
    print(f"Opening webcam (ID: {camera_id})...")
    cap = cv2.VideoCapture(camera_id)
    
    if not cap.isOpened():
        print(f"Error: Could not open webcam {camera_id}")
        return
        
    print("Press 'q' to quit.")
    
    while True:
        success, frame = cap.read()
        if not success:
            print("Failed to grab frame from webcam.")
            break
            
        # Run YOLOv8 inference on the frame
        results = model(frame, verbose=False, device=device)
        
        # Visualize the results on the frame
        annotated_frame = results[0].plot()
        
        # Display the frame
        cv2.imshow("Drone Object Detection - Live", annotated_frame)
        
        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
            
    # Release resources
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run YOLOv8 object detection on a webcam stream.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam ID (default: 0).")
    parser.add_argument("--model", type=str, default="models/best.pt", help="Path to the trained model.")
    
    args = parser.parse_args()
    detect_webcam(args.camera, args.model)
