from fastapi import HTTPException, FastAPI, Depends, Request
from pydantic import BaseModel
from contextlib import asynccontextmanager
import joblib
import logging
import os

logger = logging.getLogger("uvicorn.error")


class FakeModel:
    """Stand-in model for development: always predicts class 1."""
    def predict(self, X):
        return [1]


# import model once when app starts otherwise it is reloaded on every request
@asynccontextmanager
async def lifespan(app):
    if os.getenv("USE_FAKE_MODEL") == "1":
        logger.warning("USE_FAKE_MODEL=1: serving a FAKE model, predictions are not real")
        app.state.model = FakeModel()
    else:
        app.state.model = joblib.load("../model/wine_model.pkl")
    yield

app = FastAPI(lifespan=lifespan)

class Wine_data(BaseModel):
    alc_perc: float
    malic_acid: float
    ash: float
    alcalinity_ash: float
    mg: float
    total_phenol: float
    flavanoids: float
    nonflav_phenol: float
    proanthocyanins: float
    clr_intensity: float
    hue: float
    od: float
    proline: float

class Response(BaseModel):
    response: int


def get_model(request: Request):
    return request.app.state.model

@app.get("/")
async def health_ping():
    return {"status": "healthy"}

@app.post("/predict", response_model = Response) # function param is request
async def predict_wine(wine_features: Wine_data, model=Depends(get_model)):
    try:
        features = [[wine_features.alc_perc, wine_features.malic_acid,
                    wine_features.ash, wine_features.alcalinity_ash,
                    wine_features.mg, wine_features.total_phenol,
                    wine_features.flavanoids, wine_features.nonflav_phenol,
                    wine_features.proanthocyanins, wine_features.clr_intensity,
                    wine_features.hue, wine_features.od, wine_features.proline]]
    
        prediction = model.predict(features) # model is injected via Depends(get_model)
        return Response(response=int(prediction[0])) # function return is response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))