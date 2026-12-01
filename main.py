"""Run a reproducible 24-hour grid simulation from the command line."""

import argparse

import pandas as pd

from digital_twin import DigitalTwin
from simulation import GridSimulation


def main():
    parser = argparse.ArgumentParser(
        description="Run IOE 5.0 grid simulation"
    )
    parser.add_argument(
        "--scenario",
        choices=["normal", "peak_demand", "solar_drop", "generator_outage"],
        default="normal",
        help="Simulation scenario to run",
    )
    parser.add_argument(
        "--research-scenario",
        action="store_true",
        help=(
            "Use held-out UCI XGBoost predictions, scaled to "
            "an illustrative grid load profile"
        ),
    )

    parser.add_argument(
        "--predictions",
        default="outputs/research/test_predictions.csv",
        help="Stage 3 test_predictions.csv path",
    )

    args = parser.parse_args()

    simulation = GridSimulation(
        scenario=args.scenario,
        research_scenario=args.research_scenario,
        research_predictions_path=args.predictions,
    )

    results = simulation.run()

    # Update the lightweight digital twin and evaluate next-hour forecasts.
    twin = DigitalTwin(demand_threshold_mw=25.0)
    anomaly_records = []

    for i, (_, row) in enumerate(results.iterrows()):
        twin.update_state(
            hour=row["Hour"],
            demand_mw=row["Demand_MW"],
            renewable_mw=row["Renewable_MW"],
            plant_mw=row["Plant_MW"],
            battery_soc_pct=row["Battery_SOC_pct"],
            unmet_demand_mw=row["Unmet_Demand_MW"],
            curtailed_mw=row["Curtailed_MW"],
        )

        # Compare hour t forecast with actual demand at hour t+1.
        if i + 1 < len(results):
            next_hour_actual_demand = results.iloc[i + 1]["Demand_MW"]

            anomaly = twin.detect_anomaly(
                forecast_demand_mw=row["Forecast_Next_Hour_MW"],
                actual_demand_mw=next_hour_actual_demand,
            )

            anomaly["forecast_origin_hour"] = int(row["Hour"])
            anomaly["actual_hour"] = int(
                results.iloc[i + 1]["Hour"]
            )

            anomaly_records.append(anomaly)

    anomaly_count = sum(
        record["anomaly"] for record in anomaly_records
    )

    print("Digital-twin forecast errors:")

    for record in anomaly_records:
        print(
            f"Forecast hour {record['forecast_origin_hour']} -> "
            f"actual hour {record['actual_hour']}: "
            f"error={record['forecast_error_mw']:.2f} MW, "
            f"anomaly={record['anomaly']}"
        )

    pd.set_option("display.width", 180)

    print("\n24-hour IOE 5.0 Grid Simulation")

    print(
        results[
            [
                "Hour",
                "Supply_MW",
                "Demand_MW",
                "Post_Dispatch_Balance_MW",
                "Battery_SOC_pct",
                "Unmet_Demand_MW",
                "Curtailed_MW",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )

    print("\nSummary")

    print(
        f"Total unmet energy: "
        f"{results['Unmet_Demand_MW'].sum():.2f} MWh"
    )

    print(
        f"Renewable energy generated: "
        f"{results['Renewable_MW'].sum():.2f} MWh"
    )

    renewable_share = (
        100
        * results["Renewable_MW"].sum()
        / max(results["Supply_MW"].sum(), 1)
    )

    print(
        f"Renewable share of delivered generation: "
        f"{renewable_share:.1f}%"
    )

    print(
        f"Total operating cost proxy: "
        f"{results['Operating_Cost_Proxy'].sum():.2f}"
    )

    print(
        f"Digital-twin anomalies detected: "
        f"{anomaly_count}"
    )

    if args.research_scenario:
        print(
            f"\nDemand source: UCI held-out XGBoost forecasts, "
            f"scaled by {simulation.research_scale:.3f} MW/kW."
        )
        print(
            "This is a scaled household-profile simulation, "
            "not grid-level validation."
        )
    else:
        print(
            "\nNote: weather and demand training data are synthetic; "
            "results are simulation outputs, not field measurements."
        )


if __name__ == "__main__":
    main()