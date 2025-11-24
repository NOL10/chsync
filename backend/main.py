from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from auth import router as auth_router
from api.sleep import router as sleep_router
from api.emotion import router as emotion_router
from api.circadian import router as circadian_router
from api.fusion import router as fusion_router
from api.history import router as history_router
from routers.history import router as history_router

app = FastAPI(title="ChronoSync API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(sleep_router)
app.include_router(emotion_router)
app.include_router(circadian_router)
app.include_router(fusion_router)
app.include_router(history_router)

@app.get("/")
def root():
    return {
        "message": "Welcome to ChronoSync API",
        "docs": "/docs",
        "endpoints": [
            "/auth/register",
            "/auth/login",
            "/analyze/sleep",
            "/analyze/emotion",
            "/analyze/circadian",
            "/fusion"
        ]
    }
