from digital_twin import DigitalTwin


def test_state_update():
    twin = DigitalTwin()

    state = twin.update_state(
        hour=0,
        demand_mw=300.0,
        renewable_mw=100.0,
        plant_mw=180.0,
        battery_soc_pct=50.0,
        unmet_demand_mw=20.0,
        curtailed_mw=0.0,
    )

    assert state["hour"] == 0
    assert state["demand_mw"] == 300.0
    assert state["battery_soc_pct"] == 50.0


def test_next_state_prediction():
    twin = DigitalTwin()
    twin.update_state(
        hour=0,
        demand_mw=300.0,
        renewable_mw=100.0,
        plant_mw=180.0,
        battery_soc_pct=50.0,
    )

    prediction = twin.predict_next_state(forecast_demand_mw=350.0)

    assert prediction["forecast_demand_mw"] == 350.0
    assert prediction["available_supply_mw"] == 280.0
    assert prediction["predicted_unmet_demand_mw"] == 70.0


def test_anomaly_detection():
    twin = DigitalTwin(demand_threshold_mw=25.0)

    result = twin.detect_anomaly(
        forecast_demand_mw=300.0,
        actual_demand_mw=340.0,
    )

    assert result["forecast_error_mw"] == 40.0
    assert result["anomaly"] is True


def test_normal_prediction_is_not_anomaly():
    twin = DigitalTwin(demand_threshold_mw=25.0)

    result = twin.detect_anomaly(
        forecast_demand_mw=300.0,
        actual_demand_mw=315.0,
    )

    assert result["anomaly"] is False