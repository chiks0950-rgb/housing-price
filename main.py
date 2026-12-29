
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator
from typing import Annotated
import joblib
import pandas as pd

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("house_price_model.pkl")
model_column = joblib.load("model_columns.pkl")
locations = joblib.load("locations.pkl")


def predict_bengaluru_2022_2026(price_2017):
    return {
        y: round(price_2017 * (1.085) ** (y - 2017), 2)
        for y in [2022, 2023, 2024, 2025, 2026]
    }


@app.get("/")
def hello():
    return "Welcome to my API"


@app.get("/locations")
def get_locations():
    return locations


class HouseData(BaseModel):

    location: Annotated[
        str,
        Field(..., min_length=1)
    ]

    total_sqft: Annotated[
        float,
        Field(..., gt=0, le=50000)
    ]

    bath: Annotated[
        int,
        Field(..., ge=0, le=20)
    ]

    balcony: Annotated[
        int,
        Field(..., ge=0, le=3)
    ]

    bhk: Annotated[
        int,
        Field(..., ge=1, le=16)
    ]

    @model_validator(mode="after")
    def validate_house(self):

        minimum_sqft = {
            1: 300,
            2: 600,
            3: 900,
            4: 1200,
            5: 1500,
            6: 1800,
            7: 2400,
            8: 2400,
            9: 3200,
            10: 3300,
            11: 5000,
            13: 5425,
            16: 10000
        }

        maximum_bath = {
            1: 2,
            2: 4,
            3: 6,
            4: 8,
            5: 7,
            6: 9,
            7: 9,
            8: 8,
            9: 9,
            10: 12,
            11: 12,
            13: 13,
            16: 16
        }

        if self.bhk not in minimum_sqft:
            raise ValueError(
                "Selected BHK is not available in training data"
            )

        if self.total_sqft < minimum_sqft[self.bhk]:
            raise ValueError(
                f"For {self.bhk} BHK, minimum area should be "
                f"{minimum_sqft[self.bhk]} sq.ft."
            )

        if self.bath > maximum_bath[self.bhk]:
            raise ValueError(
                f"For {self.bhk} BHK, maximum bathrooms allowed are "
                f"{maximum_bath[self.bhk]}."
            )

        return self


@app.post("/predict")
def prediction(data: HouseData):

    house = {}

    for c in model_column:
        house[c] = 0

    house["total_sqft"] = data.total_sqft
    house["bath"] = data.bath
    house["balcony"] = data.balcony
    house["bhk"] = data.bhk

    selected_location = data.location

    if selected_location not in locations:
        raise HTTPException(
            status_code=400,
            detail="Invalid Location"
        )

    if selected_location in model_column:
        house[selected_location] = 1

    input_data = pd.DataFrame([house])

    pred = model.predict(input_data)
    pred_price = float(pred[0])

    future_prices = predict_bengaluru_2022_2026(pred_price)

    return {
        "location": selected_location,
        "predicted_prices": future_prices
    }
