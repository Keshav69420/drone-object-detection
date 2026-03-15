import os
import shutil
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from .inference import process_image, process_video

router = APIRouter()

@router.get("/health")
async def health_check():
    """
    Basic health check endpoint.
    """
    return {"status": "ok"}

@router.post("/detect/image")
async def detect_image(file: UploadFile = File(...)):
    """
    Accepts an image upload and returns YOLO bounding box detections 
    along with the path to the annotated image output.
    """
    if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        raise HTTPException(status_code=400, detail="Invalid image format. Must be PNG or JPEG.")
        
    try:
        contents = await file.read()
        results = process_image(contents)
        return JSONResponse(content=results)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/detect/video")
async def detect_video(file: UploadFile = File(...)):
    """
    Accepts a video upload, runs frame-by-frame object detection,
    and returns the local server path to the annotated video output.
    """
    if not file.filename.lower().endswith(('.mp4', '.avi', '.mov')):
        raise HTTPException(status_code=400, detail="Invalid video format. Must be MP4, AVI, or MOV.")
        
    # Save the uploaded video temporarily for OpenCV to process
    temp_dir = "data/temp"
    os.makedirs(temp_dir, exist_ok=True)
    
    import uuid
    safe_filename = f"{uuid.uuid4().hex[:8]}_{file.filename}"
    temp_path = os.path.join(temp_dir, safe_filename)
    
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        results = process_video(temp_path)
        
        # Clean up the original uploaded file from temp storage
        os.remove(temp_path)
        
        return JSONResponse(content=results)
    except Exception as e:
        if os.path.exists(temp_path):
            os.remove(temp_path) # Cleanup on failure
        raise HTTPException(status_code=500, detail=str(e))
