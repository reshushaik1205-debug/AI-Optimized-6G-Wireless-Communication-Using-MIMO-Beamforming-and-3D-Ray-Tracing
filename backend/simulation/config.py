"""Validated configuration schemas and YAML loader for the 6G simulation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "default_config.yaml"


class TransmitterConfig(BaseModel):
    """Transmitter RF configuration."""

    carrier_frequency_ghz: float = Field(
        default=140.0,
        gt=0.0,
        le=1000.0,
        description="Carrier frequency in GHz (e.g., 28-300 GHz for 6G mmWave/sub-THz).",
    )
    tx_power_dbm: float = Field(
        default=23.0,
        ge=-50.0,
        le=70.0,
        description="Transmit power in dBm.",
    )
    tx_antenna_gain_dbi: float = Field(
        default=15.0,
        ge=-10.0,
        le=60.0,
        description="Transmit antenna gain in dBi.",
    )


class ReceiverConfig(BaseModel):
    """Receiver RF and thermal noise configuration."""

    rx_antenna_gain_dbi: float = Field(
        default=10.0,
        ge=-10.0,
        le=60.0,
        description="Receive antenna gain in dBi.",
    )
    noise_figure_db: float = Field(
        default=7.0,
        ge=0.0,
        le=30.0,
        description="Receiver noise figure in dB (>= 0).",
    )
    temperature_k: float = Field(
        default=290.0,
        gt=0.0,
        le=1000.0,
        description="System noise temperature in Kelvin.",
    )


class ChannelConfig(BaseModel):
    """Wireless propagation channel configuration."""

    bandwidth_mhz: float = Field(
        default=1000.0,
        gt=0.0,
        le=100_000.0,
        description="Channel bandwidth in MHz.",
    )
    distance_m: float = Field(
        default=50.0,
        gt=0.0,
        le=100_000.0,
        description="Distance between transmitter and receiver in meters.",
    )
    path_loss_exponent: float = Field(
        default=2.0,
        ge=1.5,
        le=6.0,
        description="Log-distance path loss exponent (2.0 corresponds to free space).",
    )
    include_atmospheric_loss: bool = Field(
        default=True,
        description="Include simplified illustrative sub-THz atmospheric absorption term.",
    )
    snr_sweep_min_db: float = Field(default=-10.0, ge=-60.0, le=80.0)
    snr_sweep_max_db: float = Field(default=40.0, ge=-60.0, le=100.0)

    @model_validator(mode="after")
    def validate_snr_sweep(self) -> "ChannelConfig":
        if self.snr_sweep_max_db <= self.snr_sweep_min_db:
            raise ValueError("snr_sweep_max_db must be strictly greater than snr_sweep_min_db.")
        return self


class SimulationRunConfig(BaseModel):
    """Sweep and baseband AWGN simulation execution parameters."""

    scenario_name: str = Field(default="6G Sub-THz Baseline")
    random_seed: int = Field(default=42, ge=0)
    num_samples_sweep: int = Field(default=120, ge=10, le=5000)
    min_distance_m: float = Field(default=1.0, gt=0.0, le=10_000.0)
    max_distance_m: float = Field(default=200.0, gt=0.0, le=100_000.0)
    min_frequency_ghz: float = Field(default=1.0, gt=0.0, le=1000.0)
    max_frequency_ghz: float = Field(default=300.0, gt=0.0, le=1000.0)
    num_awgn_symbols: int = Field(default=4000, ge=100, le=100_000)

    @model_validator(mode="after")
    def validate_sweep_ranges(self) -> "SimulationRunConfig":
        if self.max_distance_m <= self.min_distance_m:
            raise ValueError("max_distance_m must be strictly greater than min_distance_m.")
        if self.max_frequency_ghz <= self.min_frequency_ghz:
            raise ValueError("max_frequency_ghz must be strictly greater than min_frequency_ghz.")
        return self


class MIMOConfig(BaseModel):
    """Configurable MIMO array, fading channel, and detection parameters."""

    num_tx_antennas: int = Field(default=4, ge=1, le=64)
    num_rx_antennas: int = Field(default=4, ge=1, le=64)
    channel_model: Literal["Rayleigh", "Rician", "AWGN"] = Field(default="Rayleigh")
    rician_k_factor_db: float = Field(default=6.0, ge=-20.0, le=40.0)
    transmission_mode: Literal["Spatial Multiplexing", "Diversity"] = Field(
        default="Spatial Multiplexing"
    )
    detector_type: Literal["MMSE", "ZF"] = Field(default="MMSE")
    num_symbols_per_stream: int = Field(default=1500, ge=100, le=50_000)
    num_channel_realizations: int = Field(default=20, ge=1, le=200)
    snr_sweep_min_db: float = Field(default=-5.0, ge=-30.0, le=40.0)
    snr_sweep_max_db: float = Field(default=30.0, ge=-20.0, le=60.0)
    snr_sweep_steps: int = Field(default=12, ge=4, le=50)
    use_link_budget_snr: bool = Field(default=True)
    manual_snr_db: float = Field(default=15.0, ge=-30.0, le=60.0)

    @model_validator(mode="after")
    def validate_mimo_snr_sweep(self) -> "MIMOConfig":
        if self.snr_sweep_max_db <= self.snr_sweep_min_db:
            raise ValueError("mimo.snr_sweep_max_db must be greater than mimo.snr_sweep_min_db.")
        return self


class WirelessSystemConfig(BaseModel):
    """Top-level validated configuration for the core 6G wireless simulation."""

    simulation: SimulationRunConfig = Field(default_factory=SimulationRunConfig)
    transmitter: TransmitterConfig = Field(default_factory=TransmitterConfig)
    receiver: ReceiverConfig = Field(default_factory=ReceiverConfig)
    channel: ChannelConfig = Field(default_factory=ChannelConfig)
    mimo: MIMOConfig = Field(default_factory=MIMOConfig)

    @classmethod
    def from_yaml(cls, path: Path | str = DEFAULT_CONFIG_PATH) -> "WirelessSystemConfig":
        """Load and validate configuration from a YAML file."""
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        with config_path.open("r", encoding="utf-8") as handle:
            raw: dict[str, Any] = yaml.safe_load(handle) or {}
        return cls.model_validate(raw)
