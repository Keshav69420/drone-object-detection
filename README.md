# Real-Time Drone Object Detection using YOLOv8, OpenCV, and Docker

This project implements an end-to-end pipeline for real-time object detection from drone aerial imagery using YOLOv8 and OpenCV. The system is capable of detecting objects (pedestrians, cars, bicycles, trucks, buses, etc.) from images, videos, and live webcam streams.

The project is structured for production deployment: the model is trained once locally, and the trained weights are packaged into a Docker container that performs **inference only**.

## 🚀 Features

- **YOLOv8 Integration**: State-of-the-art object detection using Ultralytics YOLOv8.
- **GPU Acceleration**: Strictly optimized for NVIDIA GPUs with CUDA support.
- **VisDrone Dataset**: Pre-configured to train on the VisDrone dataset (aerial imagery).
- **Multiple Inference Modes**: Support for images, videos, and real-time webcam streams.
- **Dockerized Deployment**: Clean, isolated inference environment using Docker and Docker Compose.
- **Production-Ready Structure**: Modular code, separated concerns, and clear documentation.

## ⚠️ Requirements

- **NVIDIA GPU**: This project requires an NVIDIA GPU with CUDA support.
- **CUDA Toolkit**: Ensure CUDA is installed and properly configured.
- **No CPU Fallback**: The scripts are hardcoded to run on GPU and will exit if a CUDA-capable device is not detected.

## 🔧 Troubleshooting GPU (CUDA)

If you have an NVIDIA GPU (like an RTX 3070 Ti) but get a `CUDA GPU not detected` error, it's likely because the CPU-only version of PyTorch was installed.

To fix this, run the following command in your virtual environment:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

This ensures you have the version of PyTorch that can communicate with your NVIDIA hardware.

## 📁 Project Structure

```text
project/
├── data/                  # Directory for datasets and input media
├── models/                # Directory for saved trained models
│   └── best.pt            # The trained YOLOv8 model weights
├── src/                   # Source code
│   ├── dataset_loader.py  # Script to prepare the VisDrone dataset
│   ├── train.py           # Script to train the YOLOv8 model
│   ├── detect_image.py    # Inference script for images
│   ├── detect_video.py    # Inference script for videos
│   └── realtime_webcam.py # Inference script for webcam
├── outputs/               # Directory for inference results and training logs
├── requirements.txt       # Python dependencies
├── Dockerfile             # Docker configuration for inference
├── docker-compose.yml     # Docker Compose setup
├── .dockerignore          # Files to ignore during Docker build
└── README.md              # Project documentation
```

## 🛠️ Setup & Installation (Local Training)

To train the model, you need to set up the environment locally.

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/drone-object-detection.git
   cd drone-object-detection
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🧠 Model Training (One-Time Step)

The Docker container is designed for inference only. You must train the model locally first.

1. **Prepare the dataset**:
   ```bash
   python src/dataset_loader.py
   ```

2. **Train the model**:
   ```bash
   python src/train.py
   ```
   This script will train YOLOv8 on the VisDrone dataset for 10 epochs. Once completed, it will automatically save the best model weights to `models/best.pt`.

*(Note: If you just want to test the inference scripts without training, they will automatically fall back to the pre-trained `yolov8n.pt` model.)*

## 🐳 Docker Deployment (Inference Only)

Once you have your trained model (`models/best.pt`), you can build the Docker image. The Docker container will **not** retrain the model; it only contains the inference scripts and the saved weights.

### Building the Docker Image

```bash
docker build -t drone-detector .
```

### Running Inference via Docker

You can run the inference scripts inside the Docker container. Mount your local `data` and `outputs` directories so you can provide inputs and retrieve the annotated results.

**1. Image Inference:**
```bash
# Assuming you have an image at data/sample.jpg
docker run --rm -v $(pwd)/data:/app/data -v $(pwd)/outputs:/app/outputs drone-detector src/detect_image.py data/sample.jpg
```

**2. Video Inference:**
```bash
# Assuming you have a video at data/video.mp4
docker run --rm -v $(pwd)/data:/app/data -v $(pwd)/outputs:/app/outputs drone-detector src/detect_video.py data/video.mp4
```

**3. Webcam Inference (Linux):**
To access the webcam inside Docker, you need to map the video device.
```bash
docker run --rm --device=/dev/video0 -e DISPLAY=$DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix drone-detector src/realtime_webcam.py
```

### Using Docker Compose

For a simpler workflow, you can use Docker Compose. The provided `docker-compose.yml` keeps the container alive so you can execute commands interactively.

1. **Start the container**:
   ```bash
   docker-compose up -d
   ```

2. **Run inference commands**:
   ```bash
   docker exec -it drone-detector-app python src/detect_image.py data/sample.jpg
   ```

3. **Stop the container**:
   ```bash
   docker-compose down
   ```

## 🌐 FastAPI Backend

We have added a modern FastAPI backend that exposes the trained YOLOv8 model via REST endpoints. The API loads the model optimally in memory to process requests quickly without reloading.

### Running the API

If using Docker Compose, the API server starts automatically on port `8000`. No extra commands are needed!

You can also run it locally on your computer (instead of Docker) using:
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### Accessing Swagger UI Docs
FastAPI automatically generates an interactive documentation page. Once the server is running, visit:
👉 **[http://localhost:8000/docs](http://localhost:8000/docs)**

### API Endpoints Examples

**1. Health Check**
```bash
curl http://localhost:8000/health
```

**2. Detect Objects in an Image**
```bash
curl -X POST "http://localhost:8000/detect/image" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@data/Samples/sample.jpg"
```
*Returns a JSON containing detected classes, confidences, bounding boxes, and the output path.*

**3. Detect Objects in a Video**
```bash
curl -X POST "http://localhost:8000/detect/video" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@data/SampleVideos/test.mp4"
```

## 📊 Expected Outputs

When you run inference, the scripts will output annotated media with bounding boxes and confidence scores.

- **Images**: Saved to `outputs/inference/detected_<filename>.jpg`
- **Videos**: Saved to `outputs/inference/detected_<filename>.mp4`

## 📝 License

This project is licensed under the MIT License.
