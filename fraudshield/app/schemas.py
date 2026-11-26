from datetime import datetime
from typing import Dict

from pydantic import BaseModel, ConfigDict, Field


class PredictIn(BaseModel):
    amount: float = Field(ge=0, le=1_000_000)
    time: float = Field(default=0, ge=0, description="Seconds since first transaction")
    features: Dict[str, float] = Field(default_factory=dict, description="V1..V28")


class TransactionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    created_at: datetime
    amount: float
    time_seconds: float
    probability: float
    label: str
    risk: str


class StatsOut(BaseModel):
    total: int
    frauds: int
    fraud_rate: float
    avg_probability: float
    flagged_amount: float
