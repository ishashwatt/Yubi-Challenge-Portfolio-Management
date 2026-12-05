"""Strict domain models and immutable contracts for the portfolio system."""

from __future__ import annotations

from enum import Enum, IntEnum
from typing import Dict, FrozenSet, List, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AssetClass(str, Enum):
    """Broad instrument classification for suitability and allocation."""

    TREASURY_BILL = "TREASURY_BILL"
    GOVT_BOND = "GOVT_BOND"
    CORP_BOND = "CORP_BOND"
    EQUITY_ETF = "EQUITY_ETF"


class CreditRating(IntEnum):
    """Ordered fixed-income credit quality scale."""

    UNRATED = 0
    HIGH_YIELD = 1
    BBB = 2
    A = 3
    AA = 4
    AAA = 5
    SOVEREIGN = 6


class CreditOutlook(str, Enum):
    """Early-warning credit outlook signal (Yubi Accumn/PoleStar style)."""

    POSITIVE = "POSITIVE"
    STABLE = "STABLE"
    NEGATIVE_WATCH = "NEGATIVE_WATCH"
    DEFAULT_WATCH = "DEFAULT_WATCH"


class RiskTier(IntEnum):
    """Client risk appetite classification."""

    CONSERVATIVE = 1
    MODERATE = 2
    BALANCED = 3
    GROWTH = 4
    INSTITUTIONAL_TREASURY = 5


class MarketRegime(str, Enum):
    """Macroeconomic and liquidity regimes detected by the MacroAgent."""

    NORMAL = "NORMAL"
    RATE_HIKE = "RATE_HIKE"
    CREDIT_STRESS = "CREDIT_STRESS"
    LIQUIDITY_CRUNCH = "LIQUIDITY_CRUNCH"


class OrderSide(str, Enum):
    """Direction of trade."""

    BUY = "BUY"
    SELL = "SELL"


class ComplianceStatus(str, Enum):
    """Outcome emitted by the deterministic ComplianceGatekeeper."""

    APPROVED = "APPROVED"
    CLIPPED = "CLIPPED"
    REJECTED = "REJECTED"


class AssetSpec(BaseModel):
    """Static metadata describing a tradable instrument."""

    model_config = ConfigDict(frozen=True)

    ticker: str
    name: str
    asset_class: AssetClass
    sector: str
    issuer: str
    initial_rating: CreditRating
    risk_level: int = Field(ge=1, le=5)
    duration_years: float = Field(ge=0.0, le=30.0)
    convexity: float = Field(ge=0.0)
    base_price: float = Field(gt=0.0)
    base_yield: float = Field(ge=0.0)
    base_annual_vol: float = Field(gt=0.0)
    base_spread_bps: float = Field(ge=0.0)
    base_adv_notional: float = Field(gt=0.0)
    min_lot_size: float = Field(default=1.0, gt=0.0)
    coupon_interval_days: int = Field(default=0, ge=0)
    maturity_day: int | None = Field(default=None, ge=1)

    @property
    def is_fixed_income(self) -> bool:
        """Return True if the instrument is subject to credit rating floors."""
        return self.asset_class in (
            AssetClass.TREASURY_BILL,
            AssetClass.GOVT_BOND,
            AssetClass.CORP_BOND,
        )


class MarketTick(BaseModel):
    """Single trading-day market snapshot across all instruments."""

    model_config = ConfigDict(frozen=True)

    day: int = Field(ge=0)
    regime: MarketRegime
    policy_rate: float
    credit_spread_bps: float
    prices: Dict[str, float]
    yields: Dict[str, float]
    ratings: Dict[str, CreditRating]
    outlooks: Dict[str, CreditOutlook] = Field(default_factory=dict)
    bid_ask_bps: Dict[str, float]
    adv_notional: Dict[str, float]
    coupons_per_unit: Dict[str, float] = Field(default_factory=dict)
    matured_tickers: FrozenSet[str] = Field(default_factory=frozenset)
    halted: FrozenSet[str] = Field(default_factory=frozenset)


class ClientMandate(BaseModel):
    """Investment policy statement and hard compliance constraints for a client."""

    model_config = ConfigDict(frozen=True)

    client_id: str
    name: str
    risk_tier: RiskTier
    initial_capital: float = Field(gt=0.0)
    max_risk_level: int = Field(ge=1, le=5)
    min_bond_rating: CreditRating
    allowed_asset_classes: FrozenSet[AssetClass]
    max_single_asset_pct: float = Field(gt=0.0, le=1.0)
    max_single_issuer_pct: float = Field(gt=0.0, le=1.0)
    max_sector_pct: float = Field(gt=0.0, le=1.0)
    max_portfolio_duration: float = Field(ge=0.0, le=30.0)
    min_cash_buffer_pct: float = Field(ge=0.0, lt=1.0)
    max_drawdown_pct: float = Field(gt=0.0, lt=1.0)
    max_daily_turnover_pct: float = Field(gt=0.0, le=1.0)
    rebalance_threshold_pct: float = Field(ge=0.0, le=0.25)

    @model_validator(mode="after")
    def _validate_consistency(self) -> "ClientMandate":
        if not self.allowed_asset_classes:
            raise ValueError("ClientMandate must allow at least one AssetClass.")
        if self.max_single_asset_pct > self.max_single_issuer_pct + 1e-9:
            raise ValueError("max_single_asset_pct cannot exceed max_single_issuer_pct.")
        return self


class AccountState(BaseModel):
    """Mutable state of a single client account managed via the ledger."""

    client_id: str
    cash: float = Field(ge=0.0)
    holdings: Dict[str, float] = Field(default_factory=dict)
    peak_nav: float = Field(gt=0.0)
    total_fees_paid: float = Field(default=0.0, ge=0.0)
    total_slippage_paid: float = Field(default=0.0, ge=0.0)
    total_traded_notional: float = Field(default=0.0, ge=0.0)
    total_coupons_received: float = Field(default=0.0, ge=0.0)
    total_maturities_received: float = Field(default=0.0, ge=0.0)

    def nav(self, prices: Dict[str, float]) -> float:
        """Compute current Net Asset Value from cash and mark-to-market holdings."""
        holdings_val = sum(qty * prices[t] for t, qty in self.holdings.items() if qty > 0.0)
        return self.cash + holdings_val


class MacroView(BaseModel):
    """Signal produced daily by the MacroRegimeAgent."""

    model_config = ConfigDict(frozen=True)

    day: int
    detected_regime: MarketRegime
    stress_score: float = Field(ge=0.0, le=1.0)
    risk_budget_multiplier: float = Field(gt=0.0, le=1.2)
    duration_tilt: float = Field(ge=-1.0, le=1.0)
    rationale: str


class RiskDirective(BaseModel):
    """Per-client risk telemetry and defensive orders produced by the RiskMonitorAgent."""

    model_config = ConfigDict(frozen=True)

    client_id: str
    current_nav: float
    drawdown_pct: float
    portfolio_duration: float
    cash_ratio: float
    risk_scale_factor: float = Field(ge=0.0, le=1.0)
    forced_liquidations: Dict[str, str] = Field(default_factory=dict)
    breach_warnings: List[str] = Field(default_factory=list)


class ProposedOrder(BaseModel):
    """Candidate order emitted by an agent before compliance gating."""

    model_config = ConfigDict(frozen=True)

    order_id: str
    client_id: str
    ticker: str
    side: OrderSide
    quantity: float
    reason: str
    is_corrective: bool = False
    agent_source: Literal["RiskMonitorAgent", "PortfolioStrategistAgent", "ExternalTest"] = (
        "PortfolioStrategistAgent"
    )


class ComplianceDecision(BaseModel):
    """Result of evaluating a ProposedOrder against deterministic invariants."""

    model_config = ConfigDict(frozen=True)

    order_id: str
    client_id: str
    ticker: str
    side: OrderSide
    status: ComplianceStatus
    requested_qty: float
    approved_qty: float = Field(ge=0.0)
    violated_rules: List[str] = Field(default_factory=list)
    notes: str = ""


class AuditRecord(BaseModel):
    """Immutable audit log entry recorded for every evaluated order."""

    model_config = ConfigDict(frozen=True)

    day: int
    order_id: str
    client_id: str
    ticker: str
    side: OrderSide
    status: ComplianceStatus
    requested_qty: float
    approved_qty: float
    executed_qty: float
    exec_price: float
    fee: float
    slippage: float
    violated_rules: List[str]
    post_nav: float
