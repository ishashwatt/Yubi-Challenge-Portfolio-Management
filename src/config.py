"""Configuration schema for simulation, compliance, and execution parameters."""

from pydantic import BaseModel, ConfigDict, Field


class SimulationConfig(BaseModel):
    """Immutable configuration controlling the 2-year multi-client simulation."""

    model_config = ConfigDict(frozen=True)

    num_clients: int = Field(default=50, ge=1, le=5000)
    num_days: int = Field(default=504, ge=1, le=2520)
    seed: int = Field(default=42)
    tx_fee_bps: float = Field(default=5.0, ge=0.0, le=100.0)
    max_adv_participation: float = Field(default=0.10, gt=0.0, le=1.0)
    enable_adversarial_shocks: bool = Field(default=True)
    enable_watchlist_protection: bool = Field(default=True)
    lookback_window: int = Field(default=20, ge=5, le=120)
    strict_invariants: bool = Field(default=True)
    epsilon: float = Field(default=1e-6, gt=0.0)
