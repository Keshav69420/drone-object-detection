from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .routes import router

app = FastAPI(
    title="Drone Object Detection API",
    description="FastAPI Backend for YOLOv8 real-time object detection",
    version="1.0.0"
)

# Allow all origins for the sake of local testing/development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include endpoint routes
app.include_router(router)

if __name__ == "__main__":
    import uvicorn
    # Typically this is run via the CLI (uvicorn api.main:app)
    # But retaining this for script-based execution support
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
