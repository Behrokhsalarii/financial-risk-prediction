"""Command-line interface: `creditrisk download | train | score | test`."""

from __future__ import annotations

import json

import typer

app = typer.Typer(add_completion=False, help="Calibrated credit default scoring toolkit.")


@app.command()
def download(force: bool = typer.Option(False, help="Re-download even if present.")) -> None:
    """Fetch the public dataset, verify SHA-256 and convert to CSV."""
    from creditrisk.data import download as dl

    path = dl(force=force)
    typer.echo(f"Dataset ready: {path}")


@app.command()
def train() -> None:
    """Run the full pipeline and write artifacts/ and reports/."""
    from creditrisk.pipeline import run

    res = run(verbose=True)
    typer.echo(
        json.dumps(
            {
                "challenger": res["selected"]["challenger"],
                "imbalance": res["selected"]["imbalance_method"],
            },
            indent=2,
        )
    )


@app.command()
def score(
    income: float = typer.Option(..., help="MonthlyIncome"),
    utilization: float = typer.Option(..., help="RevolvingUtilizationOfUnsecuredLines"),
    debt_ratio: float = typer.Option(..., help="DebtRatio"),
    late_30_59: int = typer.Option(0),
    late_60_89: int = typer.Option(0),
    late_90: int = typer.Option(0),
    open_lines: int = typer.Option(0),
    real_estate: int = typer.Option(0),
    dependents: int = typer.Option(0),
) -> None:
    """Score one applicant with the deployed champion and print decision + reason codes."""
    from creditrisk.serving import Service

    svc = Service.load()
    applicant = {
        "RevolvingUtilizationOfUnsecuredLines": utilization,
        "DebtRatio": debt_ratio,
        "MonthlyIncome": income,
        "NumberOfTime30-59DaysPastDueNotWorse": late_30_59,
        "NumberOfTime60-89DaysPastDueNotWorse": late_60_89,
        "NumberOfTimes90DaysLate": late_90,
        "NumberOfOpenCreditLinesAndLoans": open_lines,
        "NumberOfRealEstateLoansOrLines": real_estate,
        "NumberRealEstateLoansOrLines": real_estate,
        "NumberOfDependents": dependents,
    }
    typer.echo(json.dumps(svc.decide(applicant), indent=2))


@app.command("market-download")
def market_download(force: bool = typer.Option(False, help="Re-download even if present.")) -> None:
    """Fetch FRED market series (S&P 500, 10y Treasury, VIX) and write a SHA-256 manifest."""
    from marketrisk.data import download as dl

    typer.echo(json.dumps(dl(force=force), indent=2))


@app.command("market-run")
def market_run() -> None:
    """Run VaR/ES forecasts, backtests, stress, limits and capital; writes reports/market/."""
    from marketrisk.pipeline import run

    res = run(verbose=True)
    typer.echo(json.dumps(res["headline"], indent=2))


if __name__ == "__main__":
    app()
