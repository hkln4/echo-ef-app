import uuid
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from pipeline import analyze_video

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins= ["*"], #dev-only
    allow_methods= ["*"],
    allow_headers= ["*"]
)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    # generate uuid to avoid filename clashes
    job_id = uuid.uuid4().hex[:12]

    upload_path = UPLOAD_DIR / f"{job_id}_{file.filename}"
    render_path = OUTPUT_DIR / f"{job_id}_analysis.mp4"

    # save the uploaded video to the disk
    contents = await file.read()
    with open(upload_path, "wb") as f:
        f.write(contents)

    # run the  pipeline (slowest part, consider gpu)
    try:
        result = analyze_video(str(upload_path), render_path=str(render_path))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {e}")

    # att the url where the rendered video can be fetched
    result["video_url"] = f"/api/video/{job_id}"
    result["job_id"] = job_id

    return result

@app.get("/api/video/{job_id}")
def get_video(job_id: str):
    video_path = OUTPUT_DIR / f"{job_id}_analysis.mp4"
    
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Video not found")
    
    return FileResponse(video_path, media_type="video/mp4")