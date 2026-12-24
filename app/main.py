from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from . import auth, health, history, prediction
from .db import settings
from .services.prediction import PredictionService


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the ML model once at startup."""
    cfg = settings()
    app.state.prediction_service = PredictionService.load(
        cfg.model_path, cfg.meta_path, cfg.risk_medium, cfg.risk_high
    )
    yield


app = FastAPI(title="Cancel Alert", lifespan=lifespan)
app.include_router(health.router)
app.include_router(auth.router)
app.include_router(history.router)
app.include_router(prediction.router)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # Never echo passwords or request bodies in validation errors.
    errors = [{key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})
