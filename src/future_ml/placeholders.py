"""Placeholder interfaces for future Machine Learning modules in UrbanPulse.

Not implemented in the initial release (statistics, EDA, and visualization only).
"""

from __future__ import annotations


class FutureMLNotImplementedError(NotImplementedError):
    """Raised when a planned future ML module is invoked in the initial release."""


class TrafficVolumePredictor:
    """Planned future module for traffic volume forecasting."""

    def fit_predict(self) -> None:
        raise FutureMLNotImplementedError("TrafficVolumePredictor is reserved for a future ML phase.")


class AirQualityPredictor:
    """Planned future module for AQI / pollutant forecasting."""

    def fit_predict(self) -> None:
        raise FutureMLNotImplementedError("AirQualityPredictor is reserved for a future ML phase.")


class TemperatureForecaster:
    """Planned future module for temperature forecasting."""

    def fit_predict(self) -> None:
        raise FutureMLNotImplementedError("TemperatureForecaster is reserved for a future ML phase.")


class AnomalyDetector:
    """Planned future module for detecting smart-city anomalies."""

    def detect(self) -> None:
        raise FutureMLNotImplementedError("AnomalyDetector is reserved for a future ML phase.")
