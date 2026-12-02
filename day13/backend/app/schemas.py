from typing import Literal
from pydantic import BaseModel, Field


class Customer(BaseModel):
    age: int = Field(ge=18, le=80)

    tenure: int = Field(ge=0, le=120)

    monthly_charges: float = Field(
        ge=500,
        le=10000
    )

    support_calls: int = Field(
        ge=0,
        le=15
    )

    contract: Literal[
        "Monthly",
        "Quarterly",
        "Annual"
    ]