import os
import cv2
import numpy as np
import torch
from ultralytics import YOLO

# Global model instance
model = None

def load_model(model_path="models/best.pt"):
    """
    Loads the YOLO model into memory once.
    Falls back to yolov8n.pt if the custom model doesn't exist.
    """
    global model
    if model is not None:
        return model

    if not os.path.exists(model_path):
        print(f"Warning: Trained model not found at {model_path}.")
        print("Falling back to pre-trained yolov8n.pt.")
        model_path = 'yolov8n.pt'
        
    device = 0 if torch.cuda.is_available() else 'cpu'
    print(f"Loading YOLO model on device: {device}")
    model = YOLO(model_path)
    return model

def process_image(image_bytes: bytes, output_dir: str = "outputs/inference") -> dict:
    """
    Runs YOLO inference on an image from raw bytes.
    Returns the detections and the path to the annotated image.
    """
    # Load model
    yolo_model = load_model()
    
    # Convert bytes to numpy array then to OpenCV image
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Invalid image content")

    # Run inference
    device = 0 if torch.cuda.is_available() else 'cpu'
    results = yolo_model(img, device=device)
    
    # Parse results
    detections = []
    annotated_img = img.copy()
    
    for result in results:
        # Update annotated image with drawn boxes from SDK
        annotated_img = result.plot()
        
        # Extract manual data for JSON
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = result.names[cls_id]
            
            detections.append({
                "label": label,
                "confidence": round(conf, 3),
                "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
            })

    # Save the output image
    os.makedirs(output_dir, exist_ok=True)
    import uuid
    filename = f"detected_{uuid.uuid4().hex[:8]}.jpg"
    output_path = os.path.join(output_dir, filename)
    cv2.imwrite(output_path, annotated_img)
    
    return {
        "detections": detections,
        "output_path": output_path
    }

def process_video(video_path: str, output_dir: str = "outputs/inference") -> dict:
    """
    Runs YOLO inference on a video file.
    Returns the detection summary and path to the annotated video.
    """
    yolo_model = load_model()
    
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Error opening video stream or file")

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Output writer setup
    os.makedirs(output_dir, exist_ok=True)
    filename = f"detected_{os.path.basename(video_path)}"
    output_path = os.path.join(output_dir, filename)
    
    # FourCC and VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    device = 0 if torch.cuda.is_available() else 'cpu'
    total_frames = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Inference per frame
        results = yolo_model(frame, device=device, stream=True)
        
        for result in results:
            annotated_frame = result.plot()
            out.write(annotated_frame)
            
        total_frames += 1

    cap.release()
    out.release()
    
    return {
        "message": "Video processed successfully",
        "output_path": output_path,
        "frames_processed": total_frames
    }

