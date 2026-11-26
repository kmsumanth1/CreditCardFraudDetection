from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from .database import Base


class Transaction(Base):
    __tablename__ = "transactions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True)
    amount: Mapped[float] = mapped_column(Float)
    time_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    probability: Mapped[float] = mapped_column(Float)
    label: Mapped[str] = mapped_column(String(10), index=True)   # fraud | legit
    risk: Mapped[str] = mapped_column(String(10))                # low | medium | high
    features: Mapped[dict] = mapped_column(JSON, default=dict)
