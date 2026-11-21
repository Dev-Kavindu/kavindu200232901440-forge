from datetime import date as dt_date
from typing import Dict, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator

CategoryEnum = Literal["Food", "Transport", "Bills", "Other"]

class ExpenseCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=100, description="Title of the expense")
    amount: float = Field(..., gt=0, description="Amount must be greater than 0")
    category: CategoryEnum = Field(..., description="Category must be Food, Transport, Bills, or Other")
    date: str = Field(..., description="Date in YYYY-MM-DD format")

    @field_validator('date')
    @classmethod
    def validate_date(cls, v: str) -> str:
        try:
            dt_date.fromisoformat(v)
        except ValueError:
            raise ValueError("Date must be in valid YYYY-MM-DD format")
        return v

class ExpenseResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    amount: float
    category: str
    date: str

class SummaryResponse(BaseModel):
    total_spend: float
    category_breakdown: Dict[str, float]

class DeleteResponse(BaseModel):
    message: str
    id: int
