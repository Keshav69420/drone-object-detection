"""
Inference script to detect objects in a video using the trained YOLOv8 model.
"""
import os
import argparse
import cv2
import torch
from ultralytics import YOLO

def detect_video(video_path, model_path='models/best.pt', output_dir='outputs/inference'):
    """
    Runs object detection on a video file.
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
        
    if not os.path.exists(video_path):
        print(f"Error: Video not found at {video_path}")
        return

    print(f"Loading model from {model_path}...")
    model = YOLO(model_path)
    
    # Open the video file
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return
        
    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    # Create output directory and video writer
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.basename(video_path)
    output_path = os.path.join(output_dir, f"detected_{filename}")
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"Running inference on {video_path}...")
    print(f"Output will be saved to {output_path}")
    
    frame_count = 0
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
            
        frame_count += 1
        if frame_count % 30 == 0:
            print(f"Processing frame {frame_count}...")
            
        # Run YOLOv8 inference on the frame
        results = model(frame, verbose=False, device=device)
        
        # Visualize the results on the frame
        annotated_frame = results[0].plot()
        
        # Write the frame to the output video
        out.write(annotated_frame)
        
        # Display the frame (if not running in headless environment like Docker)
        if not os.environ.get('DOCKER_ENV'):
            cv2.imshow("Drone Object Detection - Video", annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
                
    # Release resources
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Video processing complete. Saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run YOLOv8 object detection on a video.")
    parser.add_argument("video", type=str, help="Path to the input video.")
    parser.add_argument("--model", type=str, default="models/best.pt", help="Path to the trained model.")
    parser.add_argument("--output", type=str, default="outputs/inference", help="Directory to save the output.")
    
    args = parser.parse_args()
    detect_video(args.video, args.model, args.output)
