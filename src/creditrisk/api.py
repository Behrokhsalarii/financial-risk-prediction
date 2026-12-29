"""FastAPI service: POST /score, GET /health. Run with `uvicorn creditrisk.api:app`."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from creditrisk.serving import Service

app = FastAPI(
    title="Credit default scoring",
    version="1.0.0",
    description="Calibrated PD, scorecard points, policy decision and reason codes.",
)
_service: Service | None = None


def service() -> Service:
    global _service
    if _service is None:
        try:
            _service = Service.load()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail="Artifacts missing; run `make train`.") from exc
    return _service


class Applicant(BaseModel):
    RevolvingUtilizationOfUnsecuredLines: float = Field(ge=0)
    age: int | None = Field(default=None, description="Accepted but NOT used by the model (ECOA).")
    NumberOfTime30_59: int | None = Field(default=0, alias="NumberOfTime30-59DaysPastDueNotWorse", ge=0)
    DebtRatio: float = Field(ge=0)
    MonthlyIncome: float | None = Field(default=None, ge=0)
    NumberOfOpenCreditLinesAndLoans: int = Field(ge=0)
    NumberOfTimes90DaysLate: int = Field(ge=0)
    NumberRealEstateLoansOrLines: int = Field(ge=0)
    NumberOfTime60_89: int = Field(default=0, alias="NumberOfTime60-89DaysPastDueNotWorse", ge=0)
    NumberOfDependents: float | None = Field(default=None, ge=0)

    model_config = {"populate_by_name": True}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/score")
def score(a: Applicant) -> dict[str, Any]:
    payload = a.model_dump(by_alias=True, exclude={"age"})
    payload["NumberOfTime30-59DaysPastDueNotWorse"] = payload.pop("NumberOfTime30-59DaysPastDueNotWorse", 0)
    payload["NumberOfTime60-89DaysPastDueNotWorse"] = payload.pop("NumberOfTime60-89DaysPastDueNotWorse", 0)
    return service().decide(payload)
