"""XGBoost demand forecaster with a reproducible synthetic training fallback."""
import numpy as np
import pandas as pd

FEATURES = ["hour", "day_type", "temperature", "lag_1", "lag_24", "rolling_24"]

class PredictiveForecaster:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.model = None
        self.model_name = "Not trained"
        self.training_rows = 0
        self.validation_mae = None
        self.validation_rmse = None
        self._history = []

    @staticmethod
    def _profile(hour, temperature, day_type):
        morning = 1.0 + 0.28 * np.exp(-0.5 * ((hour - 8) / 1.8) ** 2)
        evening = 1.0 + 0.62 * np.exp(-0.5 * ((hour - 20) / 2.2) ** 2)
        daytime = 1.0 + 0.12 * np.exp(-0.5 * ((hour - 14) / 3.0) ** 2)
        weekend_factor = np.where(day_type == 1, 0.94, 1.0)
        temperature_factor = 1.0 + 0.012 * np.maximum(temperature - 24, 0) + 0.004 * np.maximum(18 - temperature, 0)
        return 300.0 * morning * evening * daytime * weekend_factor * temperature_factor

    def train_synthetic(self, days=120):
        """Train on explicitly synthetic load profiles; replace with metered data for research."""
        rng = np.random.default_rng(self.random_state)
        n = days * 24
        t = np.arange(n)
        hour = t % 24
        day_type = (t // 24) % 7 >= 5
        day_type = day_type.astype(int)
        temperature = 25 + 7 * np.sin(2 * np.pi * (hour - 8) / 24) + rng.normal(0, 1.8, n)
        base = self._profile(hour, temperature, day_type)
        load = base + 12 * np.sin(2 * np.pi * t / 168) + rng.normal(0, 7, n)
        df = pd.DataFrame({"hour": hour, "day_type": day_type, "temperature": temperature, "load": load})
        df["lag_1"] = df["load"].shift(1)
        df["lag_24"] = df["load"].shift(24)
        df["rolling_24"] = df["load"].shift(1).rolling(24).mean()
        df = df.dropna()
        X, y = df[FEATURES], df["load"]
        split = max(1, int(len(df) * 0.8))
        X_train, y_train = X.iloc[:split], y.iloc[:split]
        X_test, y_test = X.iloc[split:], y.iloc[split:]
        try:
            from xgboost import XGBRegressor
            self.model = XGBRegressor(n_estimators=220, max_depth=4, learning_rate=0.045,
                                      subsample=0.9, colsample_bytree=0.9,
                                      objective="reg:squarederror", random_state=self.random_state,
                                      n_jobs=2)
            self.model_name = "XGBoost Regressor"
        except ImportError:
            from sklearn.ensemble import HistGradientBoostingRegressor
            self.model = HistGradientBoostingRegressor(max_iter=180, learning_rate=0.06,
                                                        max_leaf_nodes=15, random_state=self.random_state)
            self.model_name = "HistGradientBoosting fallback"
        self.model.fit(X_train, y_train)
        self.training_rows = len(X_train)
        if len(X_test):
            from sklearn.metrics import mean_absolute_error, mean_squared_error
            predictions = self.model.predict(X_test)
            self.validation_mae = float(mean_absolute_error(y_test, predictions))
            self.validation_rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
        self._history = list(load[-24:])
        return self

    def predict(self, hour, temperature=25.0, day_type=0, recent_loads=None):
        if self.model is None:
            self.train_synthetic()
        hist = list(recent_loads if recent_loads is not None else self._history)
        if len(hist) < 24:
            hist = ([300.0] * (24 - len(hist))) + hist
        features = pd.DataFrame([{
            "hour": int(hour) % 24, "day_type": int(day_type), "temperature": float(temperature),
            "lag_1": float(hist[-1]), "lag_24": float(hist[-24]),
            "rolling_24": float(np.mean(hist[-24:]))
        }], columns=FEATURES)
        return max(0.0, float(self.model.predict(features)[0]))

    def predict_demand_in_advance(self, consumers, current_hour):
        """Compatibility API; the model predicts from time and recent observed demand."""
        return self.predict((current_hour + 1) % 24)
