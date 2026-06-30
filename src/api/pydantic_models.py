from pydantic import BaseModel
from typing import Optional

class TransactionRequest(BaseModel):
    CustomerId: str
    TransactionStartTime: str
    ProductCategory: str
    ChannelId: str
    PricingStrategy: int
    TransactionAmount: float

class PredictionResponse(BaseModel):
    CustomerId: str
    Prediction: int
    Probability: float
