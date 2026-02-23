#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  NIFTY OPTIONS ENGINE — TIGHTER EDITION                                      ║
║                                                                              ║
║  ARCHITECTURE (latency-first design):                                        ║
║  • on_ticks() only enqueues — never blocks the WS receive thread            ║
║  • TickProcessor drains queue in its own thread, updates state               ║
║  • Signal loop is EVENT-DRIVEN — wakes on each tick (spot OR option)        ║
║  • IV computation cached (every 5 ticks) — outside the state lock           ║
║  • Resubscription managed by background thread with 1s debounce             ║
║  • WS reconnect runs in its own thread — never blocks management loop       ║
║  • threading.Lock (not RLock) — one writer, zero reentrance needed          ║
║                                                                              ║
║  EXPIRY: Both NIFTY and BANKNIFTY expire on TUESDAY (post-Sep 2025 SEBI)  ║
║  NIFTY BANK has NO weekly contracts. NIFTY 50 has weekly on Tuesday.       ║
║                                                                              ║
║  TIGHTENING vs stricter edition:                                             ║
║  • Consecutive-loss halt REMOVED entirely — circuit only halts on daily     ║
║    loss limit; consec_losses still tracked but never blocks trading         ║
║  • BYPASS_ALLOWS_WEAK_DOM / BYPASS_ALLOWS_SLOPE_FALL disabled               ║
║    (bypass only relaxes strength floor — dom+slope still required)          ║
║  • STRONG_SIGNAL_STR_OVERRIDE raised 0.525→0.60                             ║
║  • oi_strong bypass threshold raised 0.25→0.35                              ║
║  • TRIGGER_PERSIST_MIN raised 1→2 (2 consecutive ticks required)            ║
║  • Raw spot d2 threshold raised 8→12pts, d3 raised 15→22pts                ║
║  • Fast CE/PE tick threshold raised 5→8pts in strength accumulator          ║
║  • Trigger detector spot d2 raised 10→15, d3 raised 20→30                  ║
║  • Trigger detector CE/PE tick raised 8→12                                  ║
║  • Straddle: APPRECIATION_THRESHOLD raised 0.525→0.65 (harder to flip      ║
║    appreciating=True — all 3 sub-conditions now nearly required)            ║
║  • Straddle: STRONG_TREND_THRESHOLD raised 0.735→0.90 (must score near     ║
║    perfect to label "APPRECIATING" and feed trigger bonus)                  ║
║  • STRADDLE_MANDATORY_MIN_SCORE raised 0.18→0.35 (mandatory gate)          ║
║  • Straddle trend label no longer satisfies mandatory gate (score-only)     ║
║                                                                              ║
║  Log: nifty_tighter.log  |  Trades: nifty_tighter_trades.json             ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os, sys, json, time, logging, warnings, threading, queue
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytz
import mibian
from scipy.stats import norm
from breeze_connect import BreezeConnect

import login as l   # expects: l.api_key, l.api_secret, l.session_key

warnings.filterwarnings("ignore", category=RuntimeWarning)
np.seterr(divide="ignore", invalid="ignore")

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
try:
    import pygame
    _PYGAME = True
except ImportError:
    _PYGAME = False

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.live import Live
    from rich.text import Text
    RICH = True
except ImportError:
    RICH = False


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Config:
    EXPIRY_DATE: str = "2026-02-24"

    # ── Instrument ──
    STOCK_CODE: str = "NIFTY"
    SPOT_NAME_FRAGMENT: str = "NIFTY 50"
    STRIKE_STEP: int = 50
    LOT_SIZE: int = 25
    RISK_FREE_RATE: float = 0.065

    # ── Market structure ──
    NUM_STRIKES: int = 6
    MAX_HISTORY: int = 600

    # ── Latency architecture ──
    SIGNAL_TICK_SEC: float = 0.4
    WARMUP_TICKS: int = 5
    TICK_QUEUE_SIZE: int = 5000
    RESUB_DEBOUNCE_SEC: float = 1.0
    IV_RECOMPUTE_TICKS: int = 5

    # ── Data quality ──
    SPOT_MAX_JUMP_PCT: float = 2.0
    SPOT_JUMP_SIGMA_MULT: float = 4.0
    WS_STALE_SEC: float = 8.0          # Seconds of no spot tick before snapshot is marked stale
    WS_RECONNECT_DEAD_SEC: float = 60.0
    MIN_OPTION_LTP: float = 5.0

    # ── Strength engine ───────────────────────────────────────────────────────
    STRENGTH_DECAY_PER_SEC: float = 0.993
    STRENGTH_CAP: float = 5.0
    STRENGTH_TRADE_THRESHOLD: float = 0.84   # +5% from 0.80
    DOMINANCE_MIN_DIFF: float = 0.158        # +5% from 0.15
    TRIGGER_MIN_SCORE: float = 0.263         # +5% from 0.25
    TRIGGER_PERSIST_WINDOW: int = 3
    TRIGGER_PERSIST_MIN: int = 2            # was 1 — signal must hold 2 consecutive ticks
    STRENGTH_SLOPE_TICKS: int = 5
    OUTLIER_SIGMA: float = 3.0
    OUTLIER_MIN_HISTORY: int = 10
    SR_MIN_PERSIST_TICKS: int = 5

    # ── Strong-signal bypass ─────────────────────────────────────────────────
    STRONG_SIGNAL_BYPASS: bool = True
    STRONG_STRADDLE_SCORE: float = 0.578
    STRONG_SIGNAL_STR_OVERRIDE: float = 0.60   # was 0.525 — bypass can't cut strength below 0.60
    BYPASS_ALLOWS_WEAK_DOM: bool = False        # was True — dom must be clear even on bypass
    BYPASS_ALLOWS_SLOPE_FALL: bool = False      # was True — slope must be rising even on bypass
    BYPASS_ALLOWS_DIR_MISMATCH: bool = False

    # ── Straddle mandatory gate ──────────────────────────────────────────────
    # Score must meet threshold. Trend label alone does NOT satisfy this gate.
    STRADDLE_MANDATORY_MIN_SCORE: float = 0.45   # was 0.18 — significant raise

    # ── Straddle tracker ─────────────────────────────────────────────────────
    STRADDLE_MA_WINDOW: int = 8
    STRADDLE_MIN_HISTORY: int = 8
    STRADDLE_APPRECIATION_PCT: float = 0.315
    STRADDLE_HIGHER_LOWS: int = 2
    STRADDLE_HOLD_BONUS: bool = True
    STRADDLE_SCORE_ABOVE_MA: float = 0.4
    STRADDLE_SCORE_MA_RISING: float = 0.3
    STRADDLE_SCORE_HIGHER_LOWS: float = 0.3
    # Raised significantly: was 0.525. Now needs above_ma + ma_rising (0.70)
    # to flip appreciating=True. All 3 sub-conditions = 1.0, so 0.65 forces
    # at least 2 of 3 to be true before the straddle is considered appreciating.
    STRADDLE_APPRECIATION_THRESHOLD: float = 0.65   # was 0.525
    # Raised significantly: was 0.735. Near-perfect score (all 3 sub-conditions)
    # required to label the straddle "APPRECIATING" and feed the trigger bonus.
    STRADDLE_STRONG_TREND_THRESHOLD: float = 0.90   # was 0.735
    STRADDLE_HIGHER_LOWS_TOLERANCE: float = 0.3
    STRADDLE_MA_RISING_TOLERANCE: float = 0.001
    STRADDLE_LEG_LEADING_THRESHOLD: float = 1.05
    STRADDLE_MACD_CONTRIBUTION: float = 2.0

    # ── MACD ──
    MACD_FAST: int = 12
    MACD_SLOW: int = 26
    MACD_SIGNAL: int = 9

    # ── Nearby OI tracking ──────────────────────────────────────────────────
    OI_TRACK_OFFSETS: int = 2
    OI_EMA_ALPHA: float = 0.25
    OI_CHANGE_MIN_HISTORY: int = 5
    OI_UNWIND_THRESHOLD: float = 0.025
    OI_BUILD_THRESHOLD: float = 0.025
    OI_SIGNAL_SCORE_MAX: float = 0.45

    # ── Strength Accumulator weights ──
    STR_A_SPOT_MOVE_WEIGHT: float = 0.35
    STR_A_CE_MOVE_WEIGHT: float = 0.35
    STR_A_CE_MOVE_OPPOSITE_WEIGHT: float = 0.2
    STR_A_PE_MOVE_WEIGHT: float = 0.35
    STR_A_PE_MOVE_OPPOSITE_WEIGHT: float = 0.2
    STR_A_RAW_D2_WEIGHT: float = 0.3
    STR_A_RAW_D3_WEIGHT: float = 0.45
    STR_A_FAST_CE_WEIGHT: float = 0.25
    STR_A_FAST_CE_OPPOSITE_WEIGHT: float = 0.20
    STR_A_FAST_PE_WEIGHT: float = 0.25
    STR_A_FAST_PE_OPPOSITE_WEIGHT: float = 0.20
    STR_B_OI_FACTOR: float = 0.05
    STR_B_OI_MAX: float = 0.35
    STR_B_VOL_FACTOR: float = 1.5
    STR_B_VOL_MAX: float = 0.35
    STR_B_PCR_FACTOR: float = 0.3
    STR_B_PCR_MAX: float = 0.35
    STR_C_ABOVE_BELOW_WEIGHT: float = 0.30
    STR_C_NEAR_WEIGHT: float = 0.10
    STR_C_WEAKENING_WEIGHT: float = 0.15
    STR_C_OI_CHANGE_WEIGHT: float = 0.25

    # ── Trigger Detector weights ──
    TRIG_STRADDLE_BONUS_FACTOR: float = 0.5
    TRIG_MACD_CROSS_WEIGHT: float = 0.35
    TRIG_MACD_ABOVE_WEIGHT: float = 0.10
    TRIG_SPOT_D2_WEIGHT: float = 0.25
    TRIG_SPOT_D3_WEIGHT: float = 0.30
    TRIG_CE_MOVE_WEIGHT: float = 0.20
    TRIG_CE_MOVE_OPPOSITE_WEIGHT: float = 0.10
    TRIG_PE_MOVE_WEIGHT: float = 0.20
    TRIG_PE_MOVE_OPPOSITE_WEIGHT: float = 0.10
    TRIG_OI_SHORT_COVER_WEIGHT: float = 0.3
    TRIG_SR_BREAKOUT_WEIGHT: float = 0.3

    # ── Dynamic risk (time-of-day) — NIFTY scale ──
    SL_MORNING: float = 7.0
    TGT_MORNING: float = 18.0
    SL_MIDDAY: float = 6.0
    TGT_MIDDAY: float = 14.0
    SL_AFTERNOON: float = 5.0
    TGT_AFTERNOON: float = 11.0
    TRAIL_ACTIVATE_PTS: float = 10.0
    TRAIL_DISTANCE_PTS: float = 5.0
    TRAIL_MIN_LOCK_PTS: float = 6.0
    MAX_HOLD_SECONDS: int = 300
    QUICK_EXIT_MIN_PROFIT: float = 2.0
    QUICK_PROFIT_PTS: float = 4.0
    QUICK_PROFIT_WINDOW_SEC: int = 60
    MOMENTUM_STALL_TICKS: int = 3
    RIDE_MOMENTUM_EXTRA: float = 5.0

    # ── Circuit breaker ──
    MAX_DAILY_LOSS_PTS: float = 9999.0
    MAX_TRADES_PER_DAY: int = 9999
    # Consecutive-loss halt intentionally removed. The engine trades through
    # losing streaks — only a MAX_DAILY_LOSS_PTS breach will halt for the day.

    # ── Trade ──
    TRADE_COOLDOWN: int = 20
    POST_TIMEOUT_COOLDOWN: int = 90
    POST_TIMEOUT_SAME_DIR_BLOCK: int = 120
    SL_SAME_DIR_COOLDOWN: int = 60
    CONSEC_SL_BLOCK_TIME: int = 120
    CONSEC_SL_THRESHOLD: int = 2
    MAX_OPEN: int = 1

    # ── Capital ──
    STARTING_CAPITAL: float = 100_000.0

    # ── Market hours (IST) ──
    MARKET_OPEN_H: int = 9
    MARKET_OPEN_M: int = 15
    MARKET_CLOSE_H: int = 15
    MARKET_CLOSE_M: int = 30
    AVOID_FIRST_MINS: int = 2
    AVOID_LAST_MINS: int = 5

    # ── WebSocket Management ──
    MAX_RECONNECT_ATTEMPTS: int = 10
    BOOTSTRAP_OI_RETRIES: int = 10
    BOOTSTRAP_OI_TIMEOUT_SEC: int = 180   # 3-minute wall-clock cap on startup REST calls
    WS_QUEUE_BACKPRESSURE_YIELD_MS: int = 50
    SIGNAL_LOOP_MAX_CONSEC_ERRORS: int = 5
    SIGNAL_LOOP_ERROR_BACKOFF_BASE_MS: int = 100

    # ── Dashboard/Monitoring (ChatGPT: Dashboard uses hardcoded 3000ms) ──
    WS_LAG_WARNING_MS: int = 3000

    SOUND_FILE: str = "alert.mp3"
    TRADE_LOG: str = "nifty_tighter_trades.json"
    LOG_FILE: str = "nifty_tighter.log"
    # Only trading days listed as holidays (market closed)
    NSE_HOLIDAYS_2026: List[str] = field(default_factory=lambda: [
        "2026-01-26",  # Republic Day (Monday, market closed)
        "2026-03-25",  # Holi (Wednesday)
        "2026-04-14",  # Dr. Ambedkar Jayanti (Tuesday)
        "2026-04-17",  # Good Friday
        "2026-05-01",  # Labour Day (Friday)
        "2026-08-15",  # Independence Day (Saturday, but may be observed)
        "2026-09-02",  # Janmashtami (Wednesday)
        "2026-09-30",  # Mahatma Gandhi Jayanti (Wednesday)
        "2026-10-25",  # Diwali (Sunday, but may be observed)
        "2026-10-26",  # Diwali holiday
        "2026-11-11",  # Diwali related (Guru Nanak Jayanti)
        "2026-12-25",  # Christmas (Friday)
    ])

    def ws_expiry(self) -> str:
        return datetime.strptime(self.EXPIRY_DATE, "%Y-%m-%d").strftime("%d-%b-%Y")

    def rest_expiry(self) -> str:
        return f"{self.EXPIRY_DATE}T06:00:00.000Z"

    def validate(self):
        errors = []
        try:
            exp = datetime.strptime(self.EXPIRY_DATE, "%Y-%m-%d")
            today = datetime.now(IST).date()
            if exp.date() < today:
                self.EXPIRY_DATE = self._get_next_tuesday_str()
                exp = datetime.strptime(self.EXPIRY_DATE, "%Y-%m-%d")
                log.warning(f"EXPIRY_DATE was in the past — auto-rolled to {self.EXPIRY_DATE}")
            if exp.weekday() != 1:  # 1 = Tuesday
                errors.append(
                    f"EXPIRY_DATE {self.EXPIRY_DATE} is a {exp.strftime('%A')} — "
                    f"NIFTY expires on TUESDAY (post-Sep 2025 SEBI rule)"
                )
        except ValueError:
            errors.append("EXPIRY_DATE must be YYYY-MM-DD")
        if self.SL_MORNING >= self.TGT_MORNING:
            errors.append("SL_MORNING >= TGT_MORNING")
        if errors:
            print("\n🛑 CONFIG ERRORS:")
            for e in errors:
                print(f"   ✗ {e}")
            sys.exit(1)
    
    def _get_next_tuesday_str(self) -> str:
        today = datetime.now(IST)
        days_ahead = (1 - today.weekday()) % 7
        if days_ahead == 0 and today.hour >= 15:
            days_ahead = 7
        next_tuesday = today + timedelta(days=days_ahead)
        return next_tuesday.strftime("%Y-%m-%d")
    
    def check_and_rollover_expiry(self) -> bool:
        try:
            exp = datetime.strptime(self.EXPIRY_DATE, "%Y-%m-%d")
            today = datetime.now(IST).date()
            if exp.date() < today:
                old_expiry = self.EXPIRY_DATE
                self.EXPIRY_DATE = self._get_next_tuesday_str()
                log.critical(f"EXPIRY ROLLED: {old_expiry} → {self.EXPIRY_DATE}")
                return True
        except ValueError:
            log.error("Failed to check expiry — invalid EXPIRY_DATE format")
        return False

    def is_market_holiday(self, date: Optional[datetime] = None) -> bool:
        if date is None:
            date = datetime.now(IST)
        date_str = date.strftime("%Y-%m-%d")
        return date_str in self.NSE_HOLIDAYS_2026

    def is_trading_day(self, date: Optional[datetime] = None) -> bool:
        if date is None:
            date = datetime.now(IST)
        if date.weekday() >= 5:
            return False
        if self.is_market_holiday(date):
            return False
        return True


CFG = Config()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.FileHandler(CFG.LOG_FILE, mode="a", encoding="utf-8")],
)
log = logging.getLogger("NIFTYtight")
IST = pytz.timezone("Asia/Kolkata")
console = Console(width=120, highlight=False) if RICH else None


# ─────────────────────────────────────────────────────────────────────────────
# SOUND
# ─────────────────────────────────────────────────────────────────────────────
class Sound:
    def __init__(self):
        self._ok = False
        if _PYGAME:
            try:
                pygame.mixer.init()
                self._ok = True
            except Exception:
                pass

    def play(self):
        if self._ok and os.path.exists(CFG.SOUND_FILE):
            try:
                pygame.mixer.Sound(CFG.SOUND_FILE).play()
            except Exception:
                pass

    def stop(self):
        if self._ok:
            try:
                pygame.mixer.quit()
            except Exception:
                pass


sound = Sound()
_live_handle: Optional["Live"] = None


def print_permanent(msg: str):
    if _live_handle is not None:
        _live_handle.console.print(msg)
    elif RICH and console:
        console.print(msg)
    else:
        print(msg)


# ─────────────────────────────────────────────────────────────────────────────
# DATA STRUCTURES
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class StrikeData:
    strike: float = 0.0
    oi: float = 0.0
    volume: float = 0.0
    ltp: float = 0.0
    iv: float = np.nan
    bid: float = 0.0
    ask: float = 0.0
    ltp_ts: float = 0.0


@dataclass
class Snapshot:
    timestamp: datetime = field(default_factory=lambda: datetime.now(IST))
    is_clean: bool = True
    spot: float = np.nan
    atm_strike: float = np.nan
    pcr: float = np.nan
    total_call_oi: float = 0
    total_put_oi: float = 0
    total_call_vol: float = 0
    total_put_vol: float = 0
    iv_call: float = np.nan
    iv_put: float = np.nan
    iv_skew: float = np.nan
    max_call_oi_strike: float = np.nan
    max_put_oi_strike: float = np.nan
    max_pain: float = np.nan
    gex: float = 0.0
    atm_ce_ltp: float = np.nan
    atm_pe_ltp: float = np.nan
    call_strikes: Dict[float, StrikeData] = field(default_factory=dict)
    put_strikes: Dict[float, StrikeData] = field(default_factory=dict)
    ws_lag_ms: float = 0.0


@dataclass
class Trade:
    id: int
    direction: str
    strike: float
    entry_price: float
    entry_time: str
    entry_epoch: float = 0.0
    stop_loss: float = 0.0
    target: float = 0.0
    sl_pts: float = 15.0
    tgt_pts: float = 40.0
    strength_at_entry: float = 0.0
    trigger_at_entry: float = 0.0
    regime_at_entry: str = ""
    phase_at_entry: str = ""
    straddle_signal_at_entry: str = ""
    macd_signal_at_entry: str = ""
    peak_price: float = 0.0
    trailing_sl: Optional[float] = None
    exit_price: Optional[float] = None
    exit_time: Optional[str] = None
    exit_reason: Optional[str] = None
    pnl_pct: Optional[float] = None
    pnl_pts: Optional[float] = None
    status: str = "OPEN"
    confidence: float = 0.0
    _exiting: bool = False
    _price_fail_count: int = 0
    _ticks_since_peak: int = 0


# ─────────────────────────────────────────────────────────────────────────────
# EXIT REASON CONSTANTS & HELPERS
# ─────────────────────────────────────────────────────────────────────────────
class ExitReason:
    SL_HIT = "SL HIT"
    TRAIL_SL = "TRAIL SL"
    HARD_TIMEOUT = "HARD TIMEOUT"
    STALE_EXIT = "STALE EXIT"
    TARGET = "TARGET"
    PRICE_LOST = "PRICE LOST"
    MKT_CLOSE = "MKT CLOSE"
    
    @staticmethod
    def is_sl_exit(reason: str) -> bool:
        return ExitReason.SL_HIT in reason or ExitReason.TRAIL_SL in reason
    
    @staticmethod
    def is_timeout_exit(reason: str) -> bool:
        return ExitReason.HARD_TIMEOUT in reason or ExitReason.MKT_CLOSE in reason
    
    @staticmethod
    def is_stale_exit(reason: str) -> bool:
        return ExitReason.STALE_EXIT in reason
    
    @staticmethod
    def is_dead_exit(reason: str) -> bool:
        return (ExitReason.is_timeout_exit(reason) or 
                ExitReason.is_stale_exit(reason))


# ─────────────────────────────────────────────────────────────────────────────
# MATH HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def calc_iv(spot, strike, ltp, tte, opt_type):
    if ltp <= 0 or np.isnan(ltp) or tte <= 0:
        return np.nan
    try:
        days = max(tte * 365, 0.5)
        if opt_type == "call":
            bs = mibian.BS([spot, strike, CFG.RISK_FREE_RATE * 100, days], callPrice=ltp)
        else:
            bs = mibian.BS([spot, strike, CFG.RISK_FREE_RATE * 100, days], putPrice=ltp)
        iv = bs.impliedVolatility
        if iv is not None and 0.01 <= iv <= 200:
            return float(np.clip(iv / 100.0, 0.01, 2.0))
    except Exception:
        pass
    return np.nan


def gamma_at(spot, strike, iv, tte):
    if iv is None or iv <= 0 or np.isnan(iv) or tte <= 0 or spot <= 0:
        return 0.0
    try:
        d1 = (np.log(spot / strike) + (CFG.RISK_FREE_RATE + 0.5 * iv**2) * tte) / (iv * np.sqrt(tte))
        r = norm.pdf(d1) / (spot * iv * np.sqrt(tte))
        return 0.0 if np.isnan(r) else r
    except Exception:
        return 0.0


def net_gex(spot, calls, puts, tte):
    g = 0.0
    for s, d in calls.items():
        iv = d.iv if not np.isnan(d.iv) else 0.15
        g += gamma_at(spot, s, iv, tte) * d.oi * CFG.LOT_SIZE * spot * 0.01
    for s, d in puts.items():
        iv = d.iv if not np.isnan(d.iv) else 0.15
        g -= gamma_at(spot, s, iv, tte) * d.oi * CFG.LOT_SIZE * spot * 0.01
    return g


def calc_max_pain(calls, puts):
    strikes = sorted(set(list(calls.keys()) + list(puts.keys())))
    if not strikes:
        return np.nan
    best, bp = strikes[0], float("inf")
    for t in strikes:
        p = sum((s - t) * d.oi for s, d in calls.items() if s > t)
        p += sum((t - s) * d.oi for s, d in puts.items() if s < t)
        if p < bp:
            bp = p; best = t
    return best


def logistic_add(current, addition, cap):
    headroom = max(1.0 - current / cap, 0.0)
    return current + addition * headroom


def clamp_delta(delta, history, sigma_mult=5.0, min_hist=10):
    if len(history) < min_hist:
        return delta
    arr = np.array(history[-50:], dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) < min_hist:
        return delta
    deltas = np.diff(arr)
    if len(deltas) < min_hist - 1:
        return delta
    mu, sigma = np.mean(deltas), np.std(deltas)
    if sigma < 1e-9:
        return delta
    return float(np.clip(delta, mu - sigma_mult * sigma, mu + sigma_mult * sigma))


def get_dynamic_risk() -> Tuple[float, float, str]:
    now = datetime.now(IST)
    mins = now.hour * 60 + now.minute
    if mins < 11 * 60:
        return CFG.SL_MORNING, CFG.TGT_MORNING, "MORNING"
    elif mins < 14 * 60:
        return CFG.SL_MIDDAY, CFG.TGT_MIDDAY, "MIDDAY"
    else:
        return CFG.SL_AFTERNOON, CFG.TGT_AFTERNOON, "AFTERNOON"


# ─────────────────────────────────────────────────────────────────────────────
# MACD LINE
# ─────────────────────────────────────────────────────────────────────────────
class MACDLine:
    def __init__(self, fast: int = None, slow: int = None, signal: int = None):
        self.fast_p = fast or CFG.MACD_FAST
        self.slow_p = slow or CFG.MACD_SLOW
        self.signal_p = signal or CFG.MACD_SIGNAL
        self._ema_fast: Optional[float] = None
        self._ema_slow: Optional[float] = None
        self._ema_signal: Optional[float] = None
        self.macd: float = 0.0
        self.signal: float = 0.0
        self.histogram: float = 0.0
        self.bullish_cross: bool = False
        self.macd_above_signal: bool = False
        self._prev_macd: float = 0.0
        self._prev_signal: float = 0.0
        self._n: int = 0

    def _ema_next(self, prev: Optional[float], value: float, period: int) -> float:
        if prev is None:
            return value
        k = 2.0 / (period + 1)
        return value * k + prev * (1 - k)

    def update(self, price: float):
        if np.isnan(price) or price <= 0:
            return
        self._prev_macd = self.macd
        self._prev_signal = self.signal
        self._ema_fast = self._ema_next(self._ema_fast, price, self.fast_p)
        self._ema_slow = self._ema_next(self._ema_slow, price, self.slow_p)
        self.macd = (self._ema_fast or 0.0) - (self._ema_slow or 0.0)
        self._ema_signal = self._ema_next(self._ema_signal, self.macd, self.signal_p)
        self.signal = self._ema_signal if self._ema_signal is not None else self.macd
        self.histogram = self.macd - self.signal
        self.bullish_cross = (self._prev_macd <= self._prev_signal and self.macd > self.signal)
        self.macd_above_signal = self.macd > self.signal
        self._n += 1

    @property
    def ready(self) -> bool:
        # The signal EMA can only be meaningful after the MACD line (slow_p ticks)
        # has itself warmed up, plus another signal_p ticks for the signal EMA.
        return self._n >= self.slow_p + self.signal_p

    def status_str(self) -> str:
        if not self.ready:
            return f"warm({self._n}/{self.slow_p})"
        if self.bullish_cross:
            return "CROSS↑"
        if self.macd_above_signal:
            return f"BULL({self.histogram:+.2f})"
        return f"bear({self.histogram:+.2f})"


# ─────────────────────────────────────────────────────────────────────────────
# STRADDLE TRACKER
# ─────────────────────────────────────────────────────────────────────────────
class StraddleTracker:
    def __init__(self):
        self.histories: Dict[int, deque] = {
            -1: deque(maxlen=80),
            0:  deque(maxlen=80),
            1:  deque(maxlen=80),
        }
        self.macd_ce = MACDLine()
        self.macd_pe = MACDLine()

        self.appreciating: bool = False
        self.appreciation_dir: str = "NONE"
        self.appreciation_strength: float = 0.0
        self.straddle_trend: str = "DECAYING"

        self._ce_hist: deque = deque(maxlen=80)
        self._pe_hist: deque = deque(maxlen=80)

        self.last_straddles: Dict[int, float] = {-1: 0.0, 0: 0.0, 1: 0.0}
        self.straddle_arrows: Dict[int, str] = {-1: "~", 0: "~", 1: "~"}

    def update(self, snap: Snapshot):
        atm = snap.atm_strike
        if np.isnan(atm):
            return

        for offset in (-1, 0, 1):
            strike = atm + offset * CFG.STRIKE_STEP
            ce = snap.call_strikes.get(strike)
            pe = snap.put_strikes.get(strike)
            if ce and pe and ce.ltp > 0 and pe.ltp > 0:
                straddle_price = ce.ltp + pe.ltp
                self.histories[offset].append(straddle_price)
                self.last_straddles[offset] = straddle_price
                self.straddle_arrows[offset] = self._direction_arrow(self.histories[offset])

        if not np.isnan(snap.atm_ce_ltp) and snap.atm_ce_ltp > 0:
            self.macd_ce.update(snap.atm_ce_ltp)
            self._ce_hist.append(snap.atm_ce_ltp)
        if not np.isnan(snap.atm_pe_ltp) and snap.atm_pe_ltp > 0:
            self.macd_pe.update(snap.atm_pe_ltp)
            self._pe_hist.append(snap.atm_pe_ltp)

        self._detect_reversal(snap)

    def _direction_arrow(self, hist: deque, n: int = 5) -> str:
        if len(hist) < n + 1:
            return "~"
        h = list(hist)[-n:]
        trend = h[-1] - h[0]
        if trend > 0.5:
            return "↑↑" if trend > 2.0 else "↑"
        if trend < -0.5:
            return "↓↓" if trend < -2.0 else "↓"
        return "→"

    def _detect_reversal(self, snap: Snapshot):
        h = list(self.histories[0])
        if len(h) < CFG.STRADDLE_MIN_HISTORY:
            self.appreciating = False
            self.straddle_trend = "WARMING"
            return

        ma_window = min(CFG.STRADDLE_MA_WINDOW, len(h) // 2)
        recent_ma = np.mean(h[-ma_window:])
        older_ma = np.mean(h[-ma_window * 2: -ma_window]) if len(h) >= ma_window * 2 else h[0]
        current = h[-1]

        above_ma = (current - recent_ma) / max(recent_ma, 1.0) * 100 > CFG.STRADDLE_APPRECIATION_PCT
        ma_rising = recent_ma > older_ma * (1 + CFG.STRADDLE_MA_RISING_TOLERANCE)
        last_n = h[-CFG.STRADDLE_HIGHER_LOWS - 1:]
        higher_lows = all(last_n[i] >= last_n[i - 1] - CFG.STRADDLE_HIGHER_LOWS_TOLERANCE for i in range(1, len(last_n))) if len(last_n) >= 3 else False

        score = 0.0
        if above_ma:       score += CFG.STRADDLE_SCORE_ABOVE_MA
        if ma_rising:      score += CFG.STRADDLE_SCORE_MA_RISING
        if higher_lows:    score += CFG.STRADDLE_SCORE_HIGHER_LOWS

        self.appreciation_strength = score
        self.appreciating = score >= CFG.STRADDLE_APPRECIATION_THRESHOLD

        if score >= CFG.STRADDLE_STRONG_TREND_THRESHOLD:
            self.straddle_trend = "APPRECIATING"
        elif score >= CFG.STRADDLE_APPRECIATION_THRESHOLD:
            self.straddle_trend = "FLAT/REVERSING"
        else:
            self.straddle_trend = "DECAYING"

        if self.appreciating:
            self.appreciation_dir = self._find_leading_leg(snap)
        else:
            self.appreciation_dir = "NONE"

    def _find_leading_leg(self, snap: Snapshot) -> str:
        ce_h = list(self._ce_hist)
        pe_h = list(self._pe_hist)
        if len(ce_h) < 4 or len(pe_h) < 4:
            return "NONE"

        ce_move = ce_h[-1] - np.mean(ce_h[-5:-1]) if len(ce_h) >= 5 else 0
        pe_move = pe_h[-1] - np.mean(pe_h[-5:-1]) if len(pe_h) >= 5 else 0

        ce_macd_bull = self.macd_ce.macd_above_signal if self.macd_ce.ready else False
        pe_macd_bull = self.macd_pe.macd_above_signal if self.macd_pe.ready else False

        ce_score = ce_move + (CFG.STRADDLE_MACD_CONTRIBUTION if ce_macd_bull else 0)
        pe_score = pe_move + (CFG.STRADDLE_MACD_CONTRIBUTION if pe_macd_bull else 0)

        if ce_score > pe_score + CFG.STRADDLE_LEG_LEADING_THRESHOLD:
            return "CE"
        if pe_score > ce_score + CFG.STRADDLE_LEG_LEADING_THRESHOLD:
            return "PE"
        return "BOTH"

    def entry_signal(self) -> Tuple[bool, str, float, str]:
        if not self.appreciating or self.appreciation_dir == "NONE":
            return False, "NONE", 0.0, ""

        dir_ = self.appreciation_dir
        if dir_ == "BOTH":
            ce_m = self.macd_ce.macd_above_signal if self.macd_ce.ready else False
            pe_m = self.macd_pe.macd_above_signal if self.macd_pe.ready else False
            if ce_m and not pe_m:
                dir_ = "CE"
            elif pe_m and not ce_m:
                dir_ = "PE"
            else:
                return False, "NONE", 0.0, "Ambiguous direction"

        macd_obj = self.macd_ce if dir_ == "CE" else self.macd_pe
        macd_str = macd_obj.status_str() if macd_obj.ready else "MACD warming"
        reason = (f"Straddle {self.straddle_trend} ({self.appreciation_strength:.2f}) "
                  f"| {dir_} leading | MACD:{macd_str}")
        return True, dir_, self.appreciation_strength, reason

    def should_hold_trade(self, direction: str) -> bool:
        if not self.appreciating:
            return False
        if self.appreciation_dir in (direction, "BOTH"):
            return True
        return False

    def macd_cross_signal(self, direction: str) -> bool:
        m = self.macd_ce if direction == "CE" else self.macd_pe
        return m.bullish_cross


# ─────────────────────────────────────────────────────────────────────────────
# NEARBY OI TRACKER
# ─────────────────────────────────────────────────────────────────────────────
class NearbyOITracker:
    def __init__(self):
        self._offsets = list(range(-CFG.OI_TRACK_OFFSETS, CFG.OI_TRACK_OFFSETS + 1))
        self._ce_oi_ema: Dict[float, float] = {}
        self._pe_oi_ema: Dict[float, float] = {}
        self._ce_oi_hist: Dict[float, deque] = {}
        self._pe_oi_hist: Dict[float, deque] = {}

        self.oi_signal: str = "NEUTRAL"
        self.oi_score: float = 0.0
        self.ce_unwind_strikes: set = set()
        self.pe_unwind_strikes: set = set()
        self.ce_build_strikes: set = set()
        self.pe_build_strikes: set = set()

        self.oi_table: List[Tuple] = []
        self._last_atm: float = np.nan

    def _get_hist(self, strike: float, side: str) -> deque:
        d = self._ce_oi_hist if side == "ce" else self._pe_oi_hist
        if strike not in d:
            d[strike] = deque(maxlen=30)
        return d[strike]

    def _oi_arrow(self, hist: deque) -> str:
        if len(hist) < 2:
            return "~"
        delta = hist[-1] - hist[-2]
        prev = hist[-2]
        if prev <= 0:
            return "~"
        pct = delta / prev
        if pct >= CFG.OI_BUILD_THRESHOLD * 2:   return "↑↑"
        if pct >= CFG.OI_BUILD_THRESHOLD:         return "↑"
        if pct <= -CFG.OI_UNWIND_THRESHOLD * 2:  return "↓↓"
        if pct <= -CFG.OI_UNWIND_THRESHOLD:       return "↓"
        return "→"

    def update(self, snap: Snapshot):
        atm = snap.atm_strike
        if np.isnan(atm):
            return

        self._last_atm = atm
        ce_unwind = set(); pe_unwind = set()
        ce_build = set(); pe_build = set()
        ce_score = 0.0; pe_score = 0.0
        table = []

        for offset in self._offsets:
            strike = atm + offset * CFG.STRIKE_STEP
            ce_data = snap.call_strikes.get(strike)
            pe_data = snap.put_strikes.get(strike)
            ce_oi = ce_data.oi if ce_data else 0.0
            pe_oi = pe_data.oi if pe_data else 0.0

            prev_ce = self._ce_oi_ema.get(strike, ce_oi)
            prev_pe = self._pe_oi_ema.get(strike, pe_oi)
            ce_ema = CFG.OI_EMA_ALPHA * ce_oi + (1 - CFG.OI_EMA_ALPHA) * prev_ce
            pe_ema = CFG.OI_EMA_ALPHA * pe_oi + (1 - CFG.OI_EMA_ALPHA) * prev_pe
            self._ce_oi_ema[strike] = ce_ema
            self._pe_oi_ema[strike] = pe_ema

            ce_h = self._get_hist(strike, "ce"); ce_h.append(ce_ema)
            pe_h = self._get_hist(strike, "pe"); pe_h.append(pe_ema)

            ce_arrow = self._oi_arrow(ce_h)
            pe_arrow = self._oi_arrow(pe_h)

            if len(ce_h) >= CFG.OI_CHANGE_MIN_HISTORY and prev_ce > 0:
                ce_delta_pct = (ce_ema - prev_ce) / prev_ce
                if ce_delta_pct <= -CFG.OI_UNWIND_THRESHOLD:
                    ce_unwind.add(strike)
                    weight = 1.5 if offset == 0 else (1.2 if abs(offset) == 1 else 0.8)
                    ce_score += min(abs(ce_delta_pct) * 5, 0.2) * weight
                elif ce_delta_pct >= CFG.OI_BUILD_THRESHOLD:
                    ce_build.add(strike)
                    weight = 1.0 if offset > 0 else 0.6
                    pe_score += min(ce_delta_pct * 3, 0.15) * weight

            if len(pe_h) >= CFG.OI_CHANGE_MIN_HISTORY and prev_pe > 0:
                pe_delta_pct = (pe_ema - prev_pe) / prev_pe
                if pe_delta_pct <= -CFG.OI_UNWIND_THRESHOLD:
                    pe_unwind.add(strike)
                    weight = 1.5 if offset == 0 else (1.2 if abs(offset) == 1 else 0.8)
                    pe_score += min(abs(pe_delta_pct) * 5, 0.2) * weight
                elif pe_delta_pct >= CFG.OI_BUILD_THRESHOLD:
                    pe_build.add(strike)
                    weight = 1.0 if offset < 0 else 0.6
                    ce_score += min(pe_delta_pct * 3, 0.15) * weight

            label = (f"ATM{offset:+d}" if offset != 0 else "ATM")
            table.append((label, strike, ce_ema, ce_arrow, pe_ema, pe_arrow))

        self.ce_unwind_strikes = ce_unwind
        self.pe_unwind_strikes = pe_unwind
        self.ce_build_strikes = ce_build
        self.pe_build_strikes = pe_build
        self.oi_table = table

        ce_score = min(ce_score, CFG.OI_SIGNAL_SCORE_MAX)
        pe_score = min(pe_score, CFG.OI_SIGNAL_SCORE_MAX)
        self.oi_score = max(ce_score, pe_score)

        if ce_score > pe_score + 0.05:
            self.oi_signal = "CE"
        elif pe_score > ce_score + 0.05:
            self.oi_signal = "PE"
        else:
            self.oi_signal = "NEUTRAL"

    def trigger_contribution(self) -> Tuple[float, float, List[str]]:
        ce = 0.0; pe = 0.0; reasons = []
        if self.oi_signal == "CE" and self.oi_score > 0.05:
            ce = self.oi_score
            unwind_strikes = sorted(self.ce_unwind_strikes)
            reasons.append(f"OI:CE unwind {[int(s) for s in unwind_strikes[:2]]}")
        elif self.oi_signal == "PE" and self.oi_score > 0.05:
            pe = self.oi_score
            unwind_strikes = sorted(self.pe_unwind_strikes)
            reasons.append(f"OI:PE unwind {[int(s) for s in unwind_strikes[:2]]}")
        return ce, pe, reasons

    def confirms_direction(self, direction: str) -> bool:
        return self.oi_signal == direction or self.oi_signal == "NEUTRAL"

    def dashboard_lines(self, atm: float) -> str:
        if not self.oi_table:
            return "[dim]OI: warming up[/dim]"
        parts = []
        for label, strike, ce_oi, ce_arr, pe_oi, pe_arr in self.oi_table:
            is_atm = (strike == atm)
            ce_col = "green" if ce_arr in ("↓", "↓↓") else ("red" if ce_arr in ("↑", "↑↑") else "dim")
            pe_col = "red" if pe_arr in ("↓", "↓↓") else ("green" if pe_arr in ("↑", "↑↑") else "dim")
            if is_atm:
                label_part = f"[bold]{label}[/bold]"
            else:
                label_part = label
            parts.append(
                f"{label_part} "
                f"[{ce_col}]CE:{ce_oi/1000:.0f}k{ce_arr}[/{ce_col}]"
                f"|[{pe_col}]PE:{pe_oi/1000:.0f}k{pe_arr}[/{pe_col}]"
            )
        sig_col = "green" if self.oi_signal == "CE" else ("red" if self.oi_signal == "PE" else "dim")
        oi_sig_str = f"  │  OI signal:[{sig_col}]{self.oi_signal}({self.oi_score:.2f})[/{sig_col}]"
        return "  ".join(parts) + oi_sig_str

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL TICK QUEUE AND EVENT
# ─────────────────────────────────────────────────────────────────────────────
_TICK_Q: queue.Queue = queue.Queue(maxsize=CFG.TICK_QUEUE_SIZE)

_NEW_TICK_EVENT: threading.Event = threading.Event()

_DROPPED_TICKS_LOCK: threading.Lock = threading.Lock()
_DROPPED_TICKS: int = 0

# ─────────────────────────────────────────────────────────────────────────────
# LIVE MARKET STATE
# ─────────────────────────────────────────────────────────────────────────────
class LiveMarketState:
    def __init__(self):
        self._lock = threading.Lock()
        self.spot: float = np.nan
        self.spot_ts: float = 0.0
        self.calls: Dict[float, dict] = {}
        self.puts: Dict[float, dict] = {}
        self.ws_connected: bool = False
        self.ws_error: str = ""
        self.tick_count: int = 0
        self.last_raw_tick: dict = {}
        self._iv_cache: Dict[Tuple[float, str], float] = {}
        self._iv_tick_counter: int = 0
        self._last_snapshot_tick_count: int = 0
        # Last-valid-ltp cache: persists across ATM shifts so snapshot()
        # can fall back to a real price while new strikes warm up from WS.
        self._last_valid_ltp: Dict[Tuple[float, str], float] = {}

    def _empty_entry(self) -> dict:
        return {"ltp": 0.0, "oi": 0.0, "volume": 0.0, "bid": 0.0, "ask": 0.0, "ltp_ts": 0.0}

    def update_spot(self, ltp: float):
        with self._lock:
            self.spot = ltp
            self.spot_ts = time.monotonic()

    def update_option(self, strike: float, right: str, ltp: float,
                      oi: float, volume: float, bid: float, ask: float):
        with self._lock:
            d = self.calls if right == "call" else self.puts
            if strike not in d:
                d[strike] = self._empty_entry()
            e = d[strike]
            e["ltp"] = ltp; e["oi"] = oi; e["volume"] = volume
            e["bid"] = bid; e["ask"] = ask; e["ltp_ts"] = time.monotonic()
            # Keep last-valid-ltp cache updated on every live tick
            if ltp > 0:
                self._last_valid_ltp[(strike, right)] = ltp

    def snapshot(self) -> Optional[Snapshot]:
        with self._lock:
            if np.isnan(self.spot) or self.spot <= 0:
                return None
            now_mono = time.monotonic()
            ws_lag = (now_mono - self.spot_ts) * 1000 if self.spot_ts > 0 else 99999.0
            is_clean = ws_lag < CFG.WS_STALE_SEC * 1000
            spot = self.spot
            atm = round(spot / CFG.STRIKE_STEP) * CFG.STRIKE_STEP
            lo = atm - CFG.NUM_STRIKES * CFG.STRIKE_STEP
            hi = atm + CFG.NUM_STRIKES * CFG.STRIKE_STEP
            raw_calls = {st: dict(e) for st, e in self.calls.items() if lo <= st <= hi}
            raw_puts  = {st: dict(e) for st, e in self.puts.items()  if lo <= st <= hi}
            # Snapshot last-valid-ltp cache (read-only copy for Phase 2 outside lock)
            lv_ltp = dict(self._last_valid_ltp)
            if self.tick_count > self._last_snapshot_tick_count:
                self._iv_tick_counter += 1
                self._last_snapshot_tick_count = self.tick_count
            should_recompute_iv = (self._iv_tick_counter % CFG.IV_RECOMPUTE_TICKS) == 0

        # ── Phase 2: Build Snapshot OUTSIDE the lock ─────────────────────────
        now = datetime.now(IST)
        exp = datetime.strptime(CFG.EXPIRY_DATE, "%Y-%m-%d").replace(tzinfo=IST)
        tte = max((exp - now).total_seconds() / (365.25 * 86400), 0.0005)
        snap = Snapshot(timestamp=now, is_clean=is_clean, spot=spot, atm_strike=atm, ws_lag_ms=ws_lag)

        # MAX staleness for option ltp before we fall back to last-valid-ltp
        OPT_STALE_SEC = 15.0
        now_mono_p2 = time.monotonic()

        for st, e in raw_calls.items():
            ltp = e["ltp"]
            ltp_age = now_mono_p2 - e["ltp_ts"] if e["ltp_ts"] > 0 else 999.0
            # Fallback: if ltp is 0 or very stale, use last known valid price
            if (ltp <= 0 or ltp_age > OPT_STALE_SEC):
                fallback = lv_ltp.get((st, "call"), 0.0)
                if fallback > 0:
                    ltp = fallback
            if should_recompute_iv:
                iv = calc_iv(spot, st, ltp, tte, "call") if ltp > 0 else np.nan
                self._iv_cache[(st, "call")] = iv
            else:
                iv = self._iv_cache.get((st, "call"), np.nan)
            snap.call_strikes[st] = StrikeData(strike=st, oi=e["oi"], volume=e["volume"],
                                               ltp=ltp, iv=iv, bid=e["bid"], ask=e["ask"], ltp_ts=e["ltp_ts"])

        for st, e in raw_puts.items():
            ltp = e["ltp"]
            ltp_age = now_mono_p2 - e["ltp_ts"] if e["ltp_ts"] > 0 else 999.0
            if (ltp <= 0 or ltp_age > OPT_STALE_SEC):
                fallback = lv_ltp.get((st, "put"), 0.0)
                if fallback > 0:
                    ltp = fallback
            if should_recompute_iv:
                iv = calc_iv(spot, st, ltp, tte, "put") if ltp > 0 else np.nan
                self._iv_cache[(st, "put")] = iv
            else:
                iv = self._iv_cache.get((st, "put"), np.nan)
            snap.put_strikes[st] = StrikeData(strike=st, oi=e["oi"], volume=e["volume"],
                                              ltp=ltp, iv=iv, bid=e["bid"], ask=e["ask"], ltp_ts=e["ltp_ts"])

        snap.total_call_oi = sum(d.oi for d in snap.call_strikes.values())
        snap.total_put_oi = sum(d.oi for d in snap.put_strikes.values())
        snap.total_call_vol = sum(d.volume for d in snap.call_strikes.values())
        snap.total_put_vol = sum(d.volume for d in snap.put_strikes.values())
        if snap.total_call_oi > 0:
            snap.pcr = snap.total_put_oi / snap.total_call_oi
        ac = snap.call_strikes.get(atm)
        ap = snap.put_strikes.get(atm)
        snap.atm_ce_ltp = ac.ltp if ac else np.nan
        snap.atm_pe_ltp = ap.ltp if ap else np.nan
        snap.iv_call = ac.iv if ac else np.nan
        snap.iv_put = ap.iv if ap else np.nan
        if not np.isnan(snap.iv_put) and not np.isnan(snap.iv_call):
            snap.iv_skew = snap.iv_put - snap.iv_call
        if snap.call_strikes:
            snap.max_call_oi_strike = max(snap.call_strikes, key=lambda s: snap.call_strikes[s].oi)
        if snap.put_strikes:
            snap.max_put_oi_strike = max(snap.put_strikes, key=lambda s: snap.put_strikes[s].oi)
        snap.max_pain = calc_max_pain(snap.call_strikes, snap.put_strikes)
        snap.gex = net_gex(spot, snap.call_strikes, snap.put_strikes, tte)
        # Mark dirty only if ATM options are missing entirely — not just because of low LTP
        # (low LTP near expiry is real; absence of data is the real problem)
        if ac is None or (ac.ltp <= 0 and lv_ltp.get((atm, "call"), 0) <= 0):
            snap.is_clean = False
        if ap is None or (ap.ltp <= 0 and lv_ltp.get((atm, "put"), 0) <= 0):
            snap.is_clean = False
        # Still enforce MIN_OPTION_LTP check only when we have confirmed data
        if ac and ac.ltp > 0 and ac.ltp < CFG.MIN_OPTION_LTP:
            snap.is_clean = False
        if ap and ap.ltp > 0 and ap.ltp < CFG.MIN_OPTION_LTP:
            snap.is_clean = False
        return snap


# ─────────────────────────────────────────────────────────────────────────────
# WEBSOCKET MANAGER
# ─────────────────────────────────────────────────────────────────────────────
class WebSocketManager:
    def __init__(self, breeze: BreezeConnect, state: LiveMarketState):
        self.breeze = breeze
        self.state = state
        self._subscribed: set = set()
        self._current_atm: Optional[float] = None
        self._sub_lock = threading.Lock()
        self._pending_atm: Optional[float] = None
        self._pending_since: float = 0.0
        self._last_tick_mono: float = time.monotonic()
        self._reconnect_needed: bool = False
        self._reconnect_attempt: int = 0
        self._next_reconnect_after: float = 0.0

    def on_ticks(self, tick: dict):
        global _DROPPED_TICKS
        self._last_tick_mono = time.monotonic()
        try:
            _TICK_Q.put_nowait(tick)
        except queue.Full:
            with _DROPPED_TICKS_LOCK:
                _DROPPED_TICKS += 1
            if _DROPPED_TICKS % 100 == 0:
                log.warning(f"Tick queue full: {_DROPPED_TICKS} ticks dropped so far")
            pass

    def connect(self):
        self.breeze.on_ticks = self.on_ticks
        try:
            self.breeze.ws_connect()
            self.state.ws_connected = True
        except Exception as e:
            self.state.ws_connected = False
            self.state.ws_error = str(e)
            raise

    def subscribe_spot(self):
        try:
            self.breeze.subscribe_feeds(exchange_code="NSE", stock_code=CFG.STOCK_CODE,
                                        product_type="cash", get_exchange_quotes=True, get_market_depth=False)
        except Exception as e:
            log.error(f"subscribe_feeds NSE Cash: {e}")

    def subscribe_strikes(self, atm: float):
        with self._sub_lock:
            ws_exp = CFG.ws_expiry()
            new_keys: set = set()
            lo = atm - CFG.NUM_STRIKES * CFG.STRIKE_STEP
            hi = atm + CFG.NUM_STRIKES * CFG.STRIKE_STEP
            s = lo
            while s <= hi:
                for right in ("call", "put"):
                    new_keys.add(f"{s:.0f}_{right}")
                s += CFG.STRIKE_STEP
            to_add = new_keys - self._subscribed
            to_remove = self._subscribed - new_keys
            for key in to_remove:
                strike_s, right = key.rsplit("_", 1)
                try:
                    self.breeze.unsubscribe_feeds(exchange_code="NFO", stock_code=CFG.STOCK_CODE,
                                                   product_type="options", expiry_date=ws_exp,
                                                   strike_price=strike_s, right=right,
                                                   get_exchange_quotes=True, get_market_depth=False)
                except Exception as e:
                    log.warning(f"unsubscribe_feeds {key}: {e}")
            for key in to_add:
                strike_s, right = key.rsplit("_", 1)
                try:
                    self.breeze.subscribe_feeds(exchange_code="NFO", stock_code=CFG.STOCK_CODE,
                                                product_type="options", expiry_date=ws_exp,
                                                strike_price=strike_s, right=right,
                                                get_exchange_quotes=True, get_market_depth=False)
                except Exception as e:
                    log.warning(f"subscribe_feeds {key}: {e}")
            self._subscribed = new_keys
            self._current_atm = atm
            if to_add:
                log.info(f"WS subs: ATM={atm:.0f} +{len(to_add)} -{len(to_remove)}")

    def check_resubscribe(self, spot: float):
        if np.isnan(spot) or spot <= 0:
            return
        new_atm = round(spot / CFG.STRIKE_STEP) * CFG.STRIKE_STEP
        
        with self._sub_lock:
            if new_atm == self._current_atm:
                self._pending_atm = None
                return
            
            now = time.monotonic()
            if self._pending_atm != new_atm:
                self._pending_atm = new_atm
                self._pending_since = now
                return
            
            if (now - self._pending_since) >= CFG.RESUB_DEBOUNCE_SEC:
                current_atm_for_log = self._current_atm
                self._pending_atm = None
        
        log.info(f"ATM shifted {current_atm_for_log}→{new_atm} for {CFG.RESUB_DEBOUNCE_SEC}s, resubscribing")
        self.subscribe_strikes(new_atm)

    def reconnect_if_needed(self):
        if self._reconnect_needed:
            return

        now_ist = datetime.now(IST)
        if not CFG.is_trading_day(now_ist):
            return

        now_mono = time.monotonic()
        if now_mono < self._next_reconnect_after:
            return

        elapsed_since_tick = now_mono - self._last_tick_mono
        if elapsed_since_tick > CFG.WS_RECONNECT_DEAD_SEC:
            log.warning(
                f"WS silent for {elapsed_since_tick:.0f}s — spawning reconnect thread"
            )
            self._reconnect_needed = True
            t = threading.Thread(target=self._do_reconnect, daemon=True, name="WSReconnect")
            t.start()

    def _do_reconnect(self):
        for attempt in range(CFG.MAX_RECONNECT_ATTEMPTS):
            self._reconnect_attempt = attempt + 1
            wait_sec = min(2 ** attempt, 32.0)
            log.info(f"Reconnect attempt {self._reconnect_attempt}/{CFG.MAX_RECONNECT_ATTEMPTS} "
                     f"(waiting {wait_sec:.0f}s)...")
            time.sleep(wait_sec)
            try:
                self.disconnect()
                time.sleep(0.5)
                self.connect()
                self.subscribe_spot()
                with self.state._lock:
                    current_spot = self.state.spot
                
                if not np.isnan(current_spot) and current_spot > 0:
                    new_atm = round(current_spot / CFG.STRIKE_STEP) * CFG.STRIKE_STEP
                    self.subscribe_strikes(new_atm)
                    log.info(f"Resubscribed to strikes with live spot ATM={new_atm:.0f}")
                
                with self.state._lock:
                    self.state.calls.clear()
                    self.state.puts.clear()
                self._last_tick_mono = time.monotonic()
                self._reconnect_needed = False
                self._reconnect_attempt = 0
                log.info("WebSocket reconnected successfully")
                return
            except Exception as e:
                log.error(f"Reconnect attempt {self._reconnect_attempt} failed: {e}")
        log.critical(f"All {CFG.MAX_RECONNECT_ATTEMPTS} reconnect attempts failed — will retry in 60s")
        self._next_reconnect_after = time.monotonic() + 60.0
        self._reconnect_needed = False

    def disconnect(self):
        try:
            self.breeze.ws_disconnect()
        except Exception as e:
            log.warning(f"ws_disconnect error: {e}")
        self.state.ws_connected = False


# ─────────────────────────────────────────────────────────────────────────────
# TICK PROCESSOR — drains queue, updates state, sets event on EVERY tick
# ─────────────────────────────────────────────────────────────────────────────
class TickProcessor:
    def __init__(self, state: LiveMarketState):
        self.state = state
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.processed = 0
        self.dropped = 0
        self.last_spot_tick_mono: float = 0.0

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._run, name="TickProcessor", daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def _run(self):
        q = _TICK_Q
        state = self.state
        while self._running:
            try:
                try:
                    tick = q.get(timeout=1.0)
                except queue.Empty:
                    continue
                self._process(tick, state)
                self.processed += 1
            except Exception as e:
                log.debug(f"TickProcessor error: {e}")

    def _process(self, tick: dict, state: LiveMarketState):
        try:
            exchange = tick.get("exchange", "")
            ltp_raw = tick.get("last", 0)
            if not ltp_raw:
                return
            ltp = float(ltp_raw)
            if ltp <= 0:
                return

            if exchange == "NSE Equity":
                stock_name = tick.get("stock_name", "")
                if CFG.SPOT_NAME_FRAGMENT in stock_name.upper():
                    state.update_spot(ltp)
                    self.last_spot_tick_mono = time.monotonic()
                    _NEW_TICK_EVENT.set()
                return

            if exchange == "NSE Futures & Options":
                product = (tick.get("product_type") or "").strip()
                if product != "Options":
                    return
                strike_raw = tick.get("strike_price", "")
                right_raw = (tick.get("right") or "").strip()
                if not strike_raw or not right_raw:
                    return
                strike = float(strike_raw)
                right_norm = right_raw.lower()
                if right_norm not in ("call", "put"):
                    return
                oi = float(tick.get("OI") or 0)
                vol = float(tick.get("ttq") or 0)
                bid = float(tick.get("bPrice") or 0)
                ask = float(tick.get("sPrice") or 0)
                with state._lock:
                    state.tick_count += 1
                state.update_option(strike, right_norm, ltp, oi, vol, bid, ask)
                _NEW_TICK_EVENT.set()
        except Exception as e:
            log.debug(f"Tick parse error: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# OI BOOTSTRAP (with indefinite retries)
# ─────────────────────────────────────────────────────────────────────────────
def bootstrap_oi(breeze: BreezeConnect, state: LiveMarketState):
    rest_exp = CFG.rest_expiry()
    spot = state.spot

    deadline = time.monotonic() + CFG.BOOTSTRAP_OI_TIMEOUT_SEC

    def fetch(right):
        attempt = 0
        while True:
            try:
                r = breeze.get_option_chain_quotes(stock_code=CFG.STOCK_CODE, exchange_code="NFO",
                                                   product_type="options", expiry_date=rest_exp, right=right)
                if r.get("Status") == 200 and r.get("Success"):
                    return r["Success"]
                raise Exception(f"Status={r.get('Status')}, Success={r.get('Success')}")
            except Exception as e:
                attempt += 1
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    log.critical(f"REST bootstrap {right}: timed out after {CFG.BOOTSTRAP_OI_TIMEOUT_SEC}s ({attempt} attempts). Last error: {e}")
                    return None
                wait_sec = min(2 ** (attempt - 1), 30, remaining)
                log.warning(f"REST bootstrap {right} attempt {attempt} failed: {e} — retrying in {wait_sec:.1f}s ({remaining:.0f}s remaining)")
                time.sleep(wait_sec)

    if np.isnan(spot) or spot <= 0:
        try:
            r = breeze.get_quotes(stock_code=CFG.STOCK_CODE, exchange_code="NFO",
                                  product_type="Futures", expiry_date=rest_exp, right="Others", strike_price="0")
            if r.get("Status") == 200 and r.get("Success"):
                spot_rest = float(r["Success"][0].get("ltp", 0))
                if spot_rest > 0:
                    state.update_spot(spot_rest)
                    spot = spot_rest
        except Exception as e:
            log.warning(f"REST spot bootstrap: {e}")

    ce_data = fetch("call")
    pe_data = fetch("put")

    if not ce_data or len(ce_data) == 0:
        log.critical("RestAPI returned empty call chain. Cannot bootstrap OI. Exiting.")
        print("\n🛑 CRITICAL: REST API returned empty call chain. OI bootstrap failed.")
        print("   Cannot trade without OI data. Please check broker API / network connection.")
        sys.exit(1)
    if not pe_data or len(pe_data) == 0:
        log.critical("RestAPI returned empty put chain. Cannot bootstrap OI. Exiting.")
        print("\n🛑 CRITICAL: REST API returned empty put chain. OI bootstrap failed.")
        print("   Cannot trade without OI data. Please check broker API / network connection.")
        sys.exit(1)

    atm = round(spot / CFG.STRIKE_STEP) * CFG.STRIKE_STEP if spot > 0 else 0
    lo = atm - CFG.NUM_STRIKES * 3 * CFG.STRIKE_STEP
    hi = atm + CFG.NUM_STRIKES * 3 * CFG.STRIKE_STEP

    def seed(data, right):
        count = 0
        entries = []
        for item in data:
            try:
                st = float(item["strike_price"])
                if lo <= st <= hi:
                    oi = float(item.get("open_interest", 0) or 0)
                    vol = float(item.get("total_quantity_traded", 0) or 0)
                    entries.append((st, oi, vol))
                    count += 1
            except Exception:
                pass
        # Hold lock while mutating shared dicts — TickProcessor may be running
        with state._lock:
            d = state.calls if right == "call" else state.puts
            for st, oi, vol in entries:
                if st not in d:
                    d[st] = state._empty_entry()
                d[st]["oi"] = oi
                d[st]["volume"] = vol
        return count

    c = seed(ce_data, "call")
    p = seed(pe_data, "put")
    print(f"  ✓ OI bootstrap: {c} CE + {p} PE strikes")


# ─────────────────────────────────────────────────────────────────────────────
# MARKET DATA (with percentage‑based jump rejection)
# ─────────────────────────────────────────────────────────────────────────────
class MarketData:
    def __init__(self):
        self.history: deque = deque(maxlen=CFG.MAX_HISTORY)
        self.lock = threading.Lock()
        self.ticks = 0
        self.dirty_ticks = 0
        self._pct_moves: deque = deque(maxlen=50)  # store recent percentage moves

    @property
    def latest(self) -> Optional[Snapshot]:
        with self.lock:
            return self.history[-1] if self.history else None

    def _hist(self, attr):
        with self.lock:
            return [getattr(s, attr) for s in self.history
                    if not (isinstance(getattr(s, attr), float) and np.isnan(getattr(s, attr)))]

    def spots(self): return self._hist("spot")
    def pcrs(self): return self._hist("pcr")
    def call_ois(self): return self._hist("total_call_oi")
    def put_ois(self): return self._hist("total_put_oi")
    def ce_ltps(self): return self._hist("atm_ce_ltp")
    def pe_ltps(self): return self._hist("atm_pe_ltp")
    def get_history_slice(self, n): 
        with self.lock:
            return list(self.history)[-n:]

    def ingest(self, snap: Optional[Snapshot]) -> Optional[Snapshot]:
        if snap is None:
            return None
        with self.lock:
            if self.history:
                prev = self.history[-1].spot
                if not np.isnan(prev):
                    jump_pct = abs(snap.spot - prev) / prev * 100
                    if len(self._pct_moves) >= 5:
                        mean_pct = np.mean(self._pct_moves)
                        std_pct = np.std(self._pct_moves)
                        adaptive_threshold = mean_pct + CFG.SPOT_JUMP_SIGMA_MULT * std_pct
                        final_threshold = max(adaptive_threshold, CFG.SPOT_MAX_JUMP_PCT)
                    else:
                        final_threshold = CFG.SPOT_MAX_JUMP_PCT
                    
                    if jump_pct > final_threshold:
                        log.warning(f"Spot jump {prev:.2f}→{snap.spot:.2f} ({jump_pct:.2f}%) REJECTED (threshold: {final_threshold:.2f}%)")
                        self.dirty_ticks += 1
                        return None
                    self._pct_moves.append(jump_pct)
            if not snap.is_clean:
                self.dirty_ticks += 1
            self.history.append(snap)
            self.ticks += 1
        return snap


# ─────────────────────────────────────────────────────────────────────────────
# CIRCUIT BREAKER
# ─────────────────────────────────────────────────────────────────────────────
class CircuitBreaker:
    def __init__(self):
        self.daily_pts = 0.0
        self.daily_trades = 0
        self.consec_losses = 0   # tracked for dashboard display only — never triggers a halt
        self.halted = False
        self.halt_reason = ""
        self._last_reset_date = None
        self._halt_epoch: float = 0.0

    def check_reset(self):
        today = datetime.now(IST).date()
        if self._last_reset_date != today:
            self.daily_pts = 0.0; self.daily_trades = 0
            self.consec_losses = 0; self.halted = False; self.halt_reason = ""
            self._halt_epoch = 0.0
            self._last_reset_date = today

    def record_trade(self, pnl_pts: float):
        self.daily_pts += pnl_pts
        self.daily_trades += 1
        if pnl_pts < 0:
            self.consec_losses += 1
        else:
            self.consec_losses = 0
        # Only halt on daily loss limit — consecutive losses do NOT halt trading
        if self.daily_pts <= -CFG.MAX_DAILY_LOSS_PTS:
            self.halted = True
            self.halt_reason = f"DailyLoss {self.daily_pts:+.1f}pts"
            self._halt_epoch = time.monotonic()
            log.warning(f"Circuit halted: {self.halt_reason}")

    def can_trade(self) -> Tuple[bool, str]:
        self.check_reset()
        return (False, self.halt_reason) if self.halted else (True, "")


# ─────────────────────────────────────────────────────────────────────────────
# REGIME DETECTOR
# ─────────────────────────────────────────────────────────────────────────────
class RegimeDetector:
    def __init__(self):
        self.regime = "UNKNOWN"
        self.session_high = -np.inf
        self.session_low = np.inf
        self.session_open = np.nan

    def update(self, md: MarketData):
        spots = md.spots()
        if len(spots) < 3:
            self.regime = "WARMUP"; return
        if np.isnan(self.session_open):
            self.session_open = spots[0]
        self.session_high = max(spots)
        self.session_low = min(spots)
        rng = self.session_high - self.session_low
        move = spots[-1] - self.session_open
        try:
            if datetime.now(IST).date() == datetime.strptime(CFG.EXPIRY_DATE, "%Y-%m-%d").date():
                self.regime = "EXPIRY"; return
        except Exception:
            pass
        if rng > 60:
            self.regime = "TRENDING" if abs(move) > 40 else "VOLATILE"
        elif rng < 30 and len(spots) >= 20:
            self.regime = "SIDEWAYS"
        elif abs(move) > 30:
            self.regime = "TRENDING"
        else:
            self.regime = "NORMAL"

    def strength_mult(self):
        return {"TRENDING": 1.3, "NORMAL": 1.1, "VOLATILE": 1.2, "SIDEWAYS": 0.8,
                "EXPIRY": 0.5, "WARMUP": 0.0, "UNKNOWN": 0.0}.get(self.regime, 1.0)

    def trigger_mult(self):
        return {"TRENDING": 0.7, "NORMAL": 0.85, "VOLATILE": 0.7, "SIDEWAYS": 1.1,
                "EXPIRY": 1.5, "WARMUP": 99.0, "UNKNOWN": 99.0}.get(self.regime, 0.85)


# ─────────────────────────────────────────────────────────────────────────────
# S/R MEMORY
# ─────────────────────────────────────────────────────────────────────────────
class SRMemory:
    def __init__(self):
        self._call_oi_ema: Dict[float, float] = {}
        self._put_oi_ema: Dict[float, float] = {}
        self._ema_alpha = 0.3
        self._r_persist: Dict[float, int] = {}
        self._s_persist: Dict[float, int] = {}
        self._persist_cleanup_tick = 0
        self.resistance_levels: List[Tuple[float, float]] = []
        self.support_levels: List[Tuple[float, float]] = []
        self.resistance_change: str = "—"
        self.support_change: str = "—"
        self._prox_state: str = "NONE"
        self._prox_ticks: int = 0
        self._HYST = 5
        self._r_hist: deque = deque(maxlen=30)
        self._s_hist: deque = deque(maxlen=30)

    def update(self, snap: Snapshot):
        for st, d in snap.call_strikes.items():
            prev = self._call_oi_ema.get(st, d.oi)
            self._call_oi_ema[st] = self._ema_alpha * d.oi + (1 - self._ema_alpha) * prev
        for st, d in snap.put_strikes.items():
            prev = self._put_oi_ema.get(st, d.oi)
            self._put_oi_ema[st] = self._ema_alpha * d.oi + (1 - self._ema_alpha) * prev
        cs = sorted(self._call_oi_ema.items(), key=lambda x: x[1], reverse=True)
        ps = sorted(self._put_oi_ema.items(), key=lambda x: x[1], reverse=True)
        raw_r = [s for s, oi in cs[:3] if oi > 0]
        raw_s = [s for s, oi in ps[:3] if oi > 0]
        self._r_persist = {s: self._r_persist.get(s, 0) + 1 for s in raw_r}
        self._s_persist = {s: self._s_persist.get(s, 0) + 1 for s in raw_s}
        # Cleanup dicts every 100 ticks to prevent unbounded growth
        self._persist_cleanup_tick += 1
        if self._persist_cleanup_tick % 100 == 0:
            min_p_cleanup = max(CFG.SR_MIN_PERSIST_TICKS - 2, 1)
            self._r_persist = {k: v for k, v in self._r_persist.items() if v >= min_p_cleanup}
            self._s_persist = {k: v for k, v in self._s_persist.items() if v >= min_p_cleanup}
        min_p = CFG.SR_MIN_PERSIST_TICKS
        self.resistance_levels = [(s, self._call_oi_ema.get(s, 0)) for s in raw_r
                                  if self._r_persist.get(s, 0) >= min_p]
        self.support_levels = [(s, self._put_oi_ema.get(s, 0)) for s in raw_s
                               if self._s_persist.get(s, 0) >= min_p]
        if not self.resistance_levels and raw_r:
            self.resistance_levels = [(s, self._call_oi_ema.get(s, 0)) for s in raw_r[:1]]
        if not self.support_levels and raw_s:
            self.support_levels = [(s, self._put_oi_ema.get(s, 0)) for s in raw_s[:1]]
        if self.resistance_levels: self._r_hist.append(self.resistance_levels[0][1])
        if self.support_levels: self._s_hist.append(self.support_levels[0][1])
        self.resistance_change = self._trend(self._r_hist)
        self.support_change = self._trend(self._s_hist)

    def _trend(self, h):
        if len(h) < 10: return "—"
        hl = list(h); f = np.mean(hl[:len(hl) // 2]); s = np.mean(hl[len(hl) // 2:])
        if f <= 0: return "—"
        pct = (s - f) / f * 100
        if pct > 3: return "BUILDING"
        if pct < -3: return "WEAKENING"
        return "STEADY"

    def spot_vs_levels(self, spot):
        raw = "NONE"; r_dist = s_dist = np.nan
        if self.resistance_levels:
            R = self.resistance_levels[0][0]; r_dist = R - spot
            if spot > R + 10: raw = "ABOVE_R"
            elif abs(spot - R) < 50: raw = "NEAR_R"
        if self.support_levels:
            S = self.support_levels[0][0]; s_dist = spot - S
            if spot < S - 10: raw = "BELOW_S"
            elif abs(spot - S) < 50 and raw == "NONE": raw = "NEAR_S"
        if raw != self._prox_state:
            self._prox_ticks += 1
            if raw in ("ABOVE_R", "BELOW_S"):
                self._prox_state = raw; self._prox_ticks = 0
            elif self._prox_ticks >= self._HYST:
                self._prox_state = raw; self._prox_ticks = 0
        else:
            self._prox_ticks = 0
        return {"state": self._prox_state, "above_resistance": self._prox_state == "ABOVE_R",
                "below_support": self._prox_state == "BELOW_S", "near_resistance": self._prox_state == "NEAR_R",
                "near_support": self._prox_state == "NEAR_S", "resistance_dist": r_dist, "support_dist": s_dist}


# ─────────────────────────────────────────────────────────────────────────────
# STRENGTH ACCUMULATOR (with configurable weights)
# ─────────────────────────────────────────────────────────────────────────────
class StrengthAccumulator:
    def __init__(self):
        self.ce_strength = 0.0; self.pe_strength = 0.0; self.net_strength = 0.0
        self._last_epoch = time.monotonic()
        self._spot_bl: deque = deque(maxlen=30); self._ce_bl: deque = deque(maxlen=30)
        self._pe_bl: deque = deque(maxlen=30); self._coi_bl: deque = deque(maxlen=30)
        self._poi_bl: deque = deque(maxlen=30)
        self._pcr_ema: float = np.nan; self._pcr_ema_alpha: float = 0.2
        self._consec_dirty: int = 0; self._MAX_CONSEC_DIRTY: int = 5
        self.ce_hist: deque = deque(maxlen=200); self.pe_hist: deque = deque(maxlen=200)
        self.net_hist: deque = deque(maxlen=200)
        self.last_contribs: dict = {}

    def update(self, md: MarketData, sr: SRMemory, regime: RegimeDetector, snap_clean: bool):
        snap = md.latest
        if snap is None: return
        now = time.monotonic()
        elapsed = min(max(now - self._last_epoch, 0.1), 30.0)
        decay = CFG.STRENGTH_DECAY_PER_SEC ** elapsed
        self.ce_strength *= decay; self.pe_strength *= decay
        self._last_epoch = now

        if not snap_clean:
            self._consec_dirty += 1
            # On stale data: let decay apply naturally (do NOT reverse it).
            # Reverting decay was a bug — stale data should erode strength, not preserve it.
            self.net_strength = self.ce_strength - self.pe_strength
            self.ce_hist.append(self.ce_strength); self.pe_hist.append(self.pe_strength)
            self.net_hist.append(self.net_strength)
            return

        self._consec_dirty = 0
        spots = md.spots(); ce_l = md.ce_ltps(); pe_l = md.pe_ltps()
        coi = md.call_ois(); poi = md.put_ois()
        contribs = {}

        gA_ce = gA_pe = 0.0; gA_rc = gA_rp = ""
        if len(self._spot_bl) >= 3 and len(spots) >= 3:
            bl = np.mean(list(self._spot_bl)[:len(self._spot_bl) // 2])
            if bl > 0:
                raw = (spots[-1] - spots[-3]) / bl * 100
                pct = clamp_delta(raw, [s / bl * 100 for s in list(self._spot_bl)])
                if pct > 0.01:
                    v = min(pct * 15, CFG.STR_A_SPOT_MOVE_WEIGHT)
                    gA_ce, gA_rc = max(gA_ce, v), f"Sp↑{pct:.3f}%"
                elif pct < -0.01:
                    v = min(abs(pct) * 15, CFG.STR_A_SPOT_MOVE_WEIGHT)
                    gA_pe, gA_rp = max(gA_pe, v), f"Sp↓{pct:.3f}%"
        if len(self._ce_bl) >= 3 and len(ce_l) >= 3:
            bl = np.mean(list(self._ce_bl)[:len(self._ce_bl) // 2])
            if bl > 1:
                raw = (ce_l[-1] - ce_l[-min(4, len(ce_l))]) / bl * 100
                pct = clamp_delta(raw, [x / bl * 100 for x in list(self._ce_bl)])
                if pct > 1.0:
                    v = min(pct * 0.1, CFG.STR_A_CE_MOVE_WEIGHT)
                    gA_ce, gA_rc = max(gA_ce, v), f"CE+{pct:.1f}%"
                elif pct < -1.0:
                    v = min(abs(pct) * 0.06, CFG.STR_A_CE_MOVE_OPPOSITE_WEIGHT)
                    gA_pe, gA_rp = max(gA_pe, v), f"CE{pct:.1f}%"
        if len(self._pe_bl) >= 3 and len(pe_l) >= 3:
            bl = np.mean(list(self._pe_bl)[:len(self._pe_bl) // 2])
            if bl > 1:
                raw = (pe_l[-1] - pe_l[-min(4, len(pe_l))]) / bl * 100
                pct = clamp_delta(raw, [x / bl * 100 for x in list(self._pe_bl)])
                if pct > 1.0:
                    v = min(pct * 0.1, CFG.STR_A_PE_MOVE_WEIGHT)
                    gA_pe, gA_rp = max(gA_pe, v), f"PE+{pct:.1f}%"
                elif pct < -1.0:
                    v = min(abs(pct) * 0.06, CFG.STR_A_PE_MOVE_OPPOSITE_WEIGHT)
                    gA_ce, gA_rc = max(gA_ce, v), f"PE{pct:.1f}%"
        if len(spots) >= 3:
            raw_d2 = spots[-1] - spots[-2]; raw_d3 = spots[-1] - spots[-3]
            if raw_d2 >= 12.0:       # was 8 — raise above Nifty noise floor
                v = CFG.STR_A_RAW_D2_WEIGHT
                gA_ce = max(gA_ce, v); gA_rc = f"RAW+{raw_d2:.0f}"
            elif raw_d2 <= -12.0:
                v = CFG.STR_A_RAW_D2_WEIGHT
                gA_pe = max(gA_pe, v); gA_rp = f"RAW{raw_d2:.0f}"
            if raw_d3 >= 22.0:       # was 15
                v = CFG.STR_A_RAW_D3_WEIGHT
                gA_ce = max(gA_ce, v); gA_rc = f"RAW3+{raw_d3:.0f}"
            elif raw_d3 <= -22.0:
                v = CFG.STR_A_RAW_D3_WEIGHT
                gA_pe = max(gA_pe, v); gA_rp = f"RAW3{raw_d3:.0f}"
        if len(ce_l) >= 2:
            cd = ce_l[-1] - ce_l[-2]
            if cd >= 8.0:            # was 5 — single-tick CE move threshold
                v = CFG.STR_A_FAST_CE_WEIGHT
                gA_ce = max(gA_ce, v); gA_rc = gA_rc or f"CE_FAST+{cd:.0f}"
            elif cd <= -8.0:
                v = CFG.STR_A_FAST_CE_OPPOSITE_WEIGHT
                gA_pe = max(gA_pe, v); gA_rp = gA_rp or f"CE_FAST{cd:.0f}"
        if len(pe_l) >= 2:
            pd_v = pe_l[-1] - pe_l[-2]
            if pd_v >= 8.0:          # was 5 — single-tick PE move threshold
                v = CFG.STR_A_FAST_PE_WEIGHT
                gA_pe = max(gA_pe, v); gA_rp = gA_rp or f"PE_FAST+{pd_v:.0f}"
            elif pd_v <= -8.0:
                v = CFG.STR_A_FAST_PE_OPPOSITE_WEIGHT
                gA_ce = max(gA_ce, v); gA_rc = gA_rc or f"PE_FAST{pd_v:.0f}"
        if gA_ce > 0: contribs[f"A:{gA_rc}"] = f"+{gA_ce:.2f}CE"
        if gA_pe > 0: contribs[f"A:{gA_rp}"] = f"+{gA_pe:.2f}PE"

        # Group B: Flow-based
        gB_ce = gB_pe = 0.0; gB_rc = gB_rp = ""
        if len(self._coi_bl) >= 10 and len(coi) >= 5 and len(poi) >= 5:
            cb = np.mean(list(self._coi_bl)[:len(self._coi_bl) // 2])
            pb = np.mean(list(self._poi_bl)[:len(self._poi_bl) // 2])
            if cb > 0 and pb > 0:
                cc = (coi[-1] - coi[-min(5, len(coi))]) / cb * 100
                pc = (poi[-1] - poi[-min(5, len(poi))]) / pb * 100
                if pc > 1.0 and cc < 0.5:
                    v = min(pc * CFG.STR_B_OI_FACTOR, CFG.STR_B_OI_MAX)
                    gB_ce, gB_rc = max(gB_ce, v), f"POI+{pc:.1f}%"
                elif cc > 1.0 and pc < 0.5:
                    v = min(cc * CFG.STR_B_OI_FACTOR, CFG.STR_B_OI_MAX)
                    gB_pe, gB_rp = max(gB_pe, v), f"COI+{cc:.1f}%"
        tv = snap.total_call_vol + snap.total_put_vol
        if tv > 0:
            cr = snap.total_call_vol / tv
            if cr > 0.6:
                v = min((cr - 0.5) * CFG.STR_B_VOL_FACTOR, CFG.STR_B_VOL_MAX)
                gB_ce = max(gB_ce, v); gB_rc = f"CVol{cr:.0%}"
            elif cr < 0.4:
                v = min((0.5 - cr) * CFG.STR_B_VOL_FACTOR, CFG.STR_B_VOL_MAX)
                gB_pe = max(gB_pe, v); gB_rp = f"PVol{1-cr:.0%}"
        if not np.isnan(snap.pcr):
            self._pcr_ema = (snap.pcr if np.isnan(self._pcr_ema)
                             else self._pcr_ema_alpha * snap.pcr + (1 - self._pcr_ema_alpha) * self._pcr_ema)
            if self._pcr_ema > 1.3:
                v = min((self._pcr_ema - 1.0) * CFG.STR_B_PCR_FACTOR, CFG.STR_B_PCR_MAX)
                gB_ce = max(gB_ce, v); gB_rc = f"PCR{self._pcr_ema:.2f}"
            elif self._pcr_ema < 0.7:
                v = min((1.0 - self._pcr_ema) * CFG.STR_B_PCR_FACTOR, CFG.STR_B_PCR_MAX)
                gB_pe = max(gB_pe, v); gB_rp = f"PCR{self._pcr_ema:.2f}"
        if gB_ce > 0: contribs[f"B:{gB_rc}"] = f"+{gB_ce:.2f}CE"
        if gB_pe > 0: contribs[f"B:{gB_rp}"] = f"+{gB_pe:.2f}PE"

        # Group C: Structural
        gC_ce = gC_pe = 0.0
        si = sr.spot_vs_levels(snap.spot)
        if si["above_resistance"]: gC_ce = max(gC_ce, CFG.STR_C_ABOVE_BELOW_WEIGHT)
        elif si["below_support"]: gC_pe = max(gC_pe, CFG.STR_C_ABOVE_BELOW_WEIGHT)
        elif si["near_support"]: gC_ce = max(gC_ce, CFG.STR_C_NEAR_WEIGHT)
        elif si["near_resistance"]: gC_pe = max(gC_pe, CFG.STR_C_NEAR_WEIGHT)
        if sr.resistance_change == "WEAKENING": gC_ce = max(gC_ce, CFG.STR_C_WEAKENING_WEIGHT)
        elif sr.support_change == "WEAKENING": gC_pe = max(gC_pe, CFG.STR_C_WEAKENING_WEIGHT)
        hist = md.get_history_slice(8)
        if len(hist) >= 6:
            past = hist[-6]; atm = snap.atm_strike
            cco = snap.call_strikes.get(atm, StrikeData()).oi; pco = past.call_strikes.get(atm, StrikeData()).oi
            cpo = snap.put_strikes.get(atm, StrikeData()).oi; ppo = past.put_strikes.get(atm, StrikeData()).oi
            sd = snap.spot - past.spot
            if pco > 0 and cco < pco * 0.92 and sd > 10:
                gC_ce = max(gC_ce, CFG.STR_C_OI_CHANGE_WEIGHT)
            if ppo > 0 and cpo < ppo * 0.92 and sd < -10:
                gC_pe = max(gC_pe, CFG.STR_C_OI_CHANGE_WEIGHT)

        if spots: self._spot_bl.append(spots[-1])
        if ce_l: self._ce_bl.append(ce_l[-1])
        if pe_l: self._pe_bl.append(pe_l[-1])
        if coi: self._coi_bl.append(coi[-1])
        if poi: self._poi_bl.append(poi[-1])

        rm = regime.strength_mult()
        tot_ce = (gA_ce + gB_ce + gC_ce) * rm
        tot_pe = (gA_pe + gB_pe + gC_pe) * rm
        self.ce_strength = min(logistic_add(self.ce_strength, tot_ce, CFG.STRENGTH_CAP), CFG.STRENGTH_CAP)
        self.pe_strength = min(logistic_add(self.pe_strength, tot_pe, CFG.STRENGTH_CAP), CFG.STRENGTH_CAP)
        self.net_strength = self.ce_strength - self.pe_strength
        self.ce_hist.append(self.ce_strength); self.pe_hist.append(self.pe_strength)
        self.net_hist.append(self.net_strength)
        self.last_contribs = contribs

    def dominant(self):
        return ("CE", self.ce_strength) if self.ce_strength >= self.pe_strength else ("PE", self.pe_strength)

    def dominance_clear(self):
        return abs(self.ce_strength - self.pe_strength) >= CFG.DOMINANCE_MIN_DIFF

    def slope_ok(self):
        n = CFG.STRENGTH_SLOPE_TICKS
        dd, _ = self.dominant()
        h = self.ce_hist if dd == "CE" else self.pe_hist
        if len(h) < n + 2: return True
        recent = list(h)[-n:]
        return recent[-1] >= recent[0] - 0.15


# ─────────────────────────────────────────────────────────────────────────────
# TRIGGER DETECTOR (with configurable weights)
# ─────────────────────────────────────────────────────────────────────────────
class TriggerDetector:
    def __init__(self):
        self._ring: deque = deque(maxlen=CFG.TRIGGER_PERSIST_WINDOW)

    def reset(self):
        self._ring.clear()

    def detect(self, md: MarketData, sr: SRMemory, regime: RegimeDetector,
               straddle: "StraddleTracker", oi_tracker: "NearbyOITracker"):
        snap = md.latest
        if snap is None or md.ticks < 5:
            if md.ticks >= 3: self._ring.append((0, "NONE"))
            return 0, "NONE", [], False
        if not snap.is_clean:
            return 0, "NONE", ["Stale"], False

        ce_s = pe_s = 0.0
        r_ce: List[str] = []
        r_pe: List[str] = []
        spots = md.spots(); ce_l = md.ce_ltps(); pe_l = md.pe_ltps()

        # Straddle appreciation
        straddle_fired, straddle_dir, straddle_score, straddle_reason = straddle.entry_signal()
        if straddle_fired:
            bonus = straddle_score * CFG.TRIG_STRADDLE_BONUS_FACTOR
            if straddle_dir == "CE":
                ce_s += bonus; r_ce.append(f"⚡{straddle_reason[:50]}")
            elif straddle_dir == "PE":
                pe_s += bonus; r_pe.append(f"⚡{straddle_reason[:50]}")

        # MACD cross
        if straddle.macd_cross_signal("CE"):
            ce_s += CFG.TRIG_MACD_CROSS_WEIGHT; r_ce.append("📈 CE MACD bullish cross")
        if straddle.macd_cross_signal("PE"):
            pe_s += CFG.TRIG_MACD_CROSS_WEIGHT; r_pe.append("📈 PE MACD bullish cross")

        # MACD above signal
        if straddle.macd_ce.macd_above_signal and straddle.macd_ce.ready:
            ce_s += CFG.TRIG_MACD_ABOVE_WEIGHT; r_ce.append(f"MACD above signal CE ({straddle.macd_ce.histogram:+.2f})")
        if straddle.macd_pe.macd_above_signal and straddle.macd_pe.ready:
            pe_s += CFG.TRIG_MACD_ABOVE_WEIGHT; r_pe.append(f"MACD above signal PE ({straddle.macd_pe.histogram:+.2f})")

        # Spot/option price momentum
        if len(spots) >= 3:
            d2 = spots[-1] - spots[-2]; d3 = spots[-1] - spots[-3]
            if d2 > 15:              # was 10 — Nifty trigger needs real move
                ce_s += CFG.TRIG_SPOT_D2_WEIGHT; r_ce.append(f"Spot {d2:+.0f}pts this tick")
            elif d2 < -15:
                pe_s += CFG.TRIG_SPOT_D2_WEIGHT; r_pe.append(f"Spot {d2:.0f}pts this tick")
            if d3 > 30:              # was 20
                ce_s += CFG.TRIG_SPOT_D3_WEIGHT; r_ce.append(f"Spot {d3:+.0f}pts over 3t")
            elif d3 < -30:
                pe_s += CFG.TRIG_SPOT_D3_WEIGHT; r_pe.append(f"Spot {d3:.0f}pts over 3t")

        if len(ce_l) >= 3:
            cd = ce_l[-1] - ce_l[-2]
            if cd > 12:              # was 8 — option tick CE threshold
                ce_s += CFG.TRIG_CE_MOVE_WEIGHT; r_ce.append(f"CE +₹{cd:.1f}")
            elif cd < -12:
                pe_s += CFG.TRIG_CE_MOVE_OPPOSITE_WEIGHT; r_pe.append(f"CE -₹{abs(cd):.1f}")
        if len(pe_l) >= 3:
            pd_v = pe_l[-1] - pe_l[-2]
            if pd_v > 12:            # was 8 — option tick PE threshold
                pe_s += CFG.TRIG_PE_MOVE_WEIGHT; r_pe.append(f"PE +₹{pd_v:.1f}")
            elif pd_v < -12:
                ce_s += CFG.TRIG_PE_MOVE_OPPOSITE_WEIGHT; r_ce.append(f"PE -₹{abs(pd_v):.1f}")

        # OI short covering
        hist = md.get_history_slice(5)
        if len(hist) >= 4:
            past = hist[-4]; atm = snap.atm_strike
            cco = snap.call_strikes.get(atm, StrikeData()).oi
            pco = past.call_strikes.get(atm, StrikeData()).oi
            cpo = snap.put_strikes.get(atm, StrikeData()).oi
            ppo = past.put_strikes.get(atm, StrikeData()).oi
            sd = snap.spot - past.spot
            if pco > 0 and cco < pco * 0.93 and sd > 10:
                ce_s += CFG.TRIG_OI_SHORT_COVER_WEIGHT; r_ce.append(f"CE short-covering OI-{(1-cco/pco)*100:.0f}%")
            if ppo > 0 and cpo < ppo * 0.93 and sd < -10:
                pe_s += CFG.TRIG_OI_SHORT_COVER_WEIGHT; r_pe.append(f"PE short-covering OI-{(1-cpo/ppo)*100:.0f}%")

        # SR breakout
        si = sr.spot_vs_levels(snap.spot)
        if si["above_resistance"]:
            ce_s += CFG.TRIG_SR_BREAKOUT_WEIGHT; r_ce.append(f"R-break {sr.resistance_levels[0][0]:.0f}")
        if si["below_support"]:
            pe_s += CFG.TRIG_SR_BREAKOUT_WEIGHT; r_pe.append(f"S-break {sr.support_levels[0][0]:.0f}")

        # Nearby OI flow
        oi_ce, oi_pe, oi_reasons = oi_tracker.trigger_contribution()
        if oi_ce > 0:
            ce_s += oi_ce; r_ce.extend(oi_reasons)
        if oi_pe > 0:
            pe_s += oi_pe; r_pe.extend(oi_reasons)

        if ce_s > pe_s and ce_s > 0: t_dir, t_sc, t_r = "CE", ce_s, r_ce
        elif pe_s > ce_s and pe_s > 0: t_dir, t_sc, t_r = "PE", pe_s, r_pe
        else: t_dir, t_sc, t_r = "NONE", 0.0, []

        self._ring.append((t_sc, t_dir))
        eff = CFG.TRIGGER_MIN_SCORE * regime.trigger_mult()

        if t_dir == "NONE" or t_sc < eff:
            return t_sc, t_dir, t_r, False

        persist_min = 1 if regime.regime == "TRENDING" else CFG.TRIGGER_PERSIST_MIN
        cnt = sum(1 for s, d in self._ring if d == t_dir and s >= eff)
        return t_sc, t_dir, t_r, cnt >= persist_min


# ─────────────────────────────────────────────────────────────────────────────
# PAPER TRADER
# ─────────────────────────────────────────────────────────────────────────────
class PaperTrader:
    def __init__(self, md: MarketData, circuit: CircuitBreaker, straddle: StraddleTracker):
        self.md = md
        self.circuit = circuit
        self.straddle = straddle
        self.trades: List[Trade] = []
        self.capital = CFG.STARTING_CAPITAL
        self._nid = 1
        self._last_epoch = 0.0
        self._last_exit_reason = ""
        self._last_exit_direction = ""
        self._last_exit_epoch = 0.0
        self._lock = threading.Lock()
        self._load()

    def _load(self):
        if not os.path.exists(CFG.TRADE_LOG):
            return
        try:
            with open(CFG.TRADE_LOG) as f:
                d = json.load(f)
            self.capital = d.get("capital", CFG.STARTING_CAPITAL)
            self._nid = d.get("next_id", 1)
            valid = Trade.__dataclass_fields__
            for t in d.get("trades", []):
                self.trades.append(Trade(**{k: v for k, v in t.items() if k in valid}))
        except Exception as e:
            log.error(f"Load: {e}")

    def _save(self):
        try:
            tmp = CFG.TRADE_LOG + ".tmp"
            data = {"capital": round(self.capital, 2), "next_id": self._nid,
                    "trades": [{k: v for k, v in t.__dict__.items()} for t in self.trades[-500:]]}
            with open(tmp, "w") as f:
                json.dump(data, f, indent=2, default=str)
                f.flush(); os.fsync(f.fileno())
            os.replace(tmp, CFG.TRADE_LOG)
        except Exception as e:
            log.error(f"Save: {e}")

    @property
    def open_trades(self): return [t for t in self.trades if t.status == "OPEN"]
    @property
    def closed_trades(self): return [t for t in self.trades if t.status != "OPEN"]
    @property
    def wins(self): return sum(1 for t in self.closed_trades if t.status == "WIN")
    @property
    def losses(self): return sum(1 for t in self.closed_trades if t.status == "LOSS")
    @property
    def win_rate(self): return (self.wins / len(self.closed_trades) * 100) if self.closed_trades else 0
    @property
    def total_return(self): return (self.capital - CFG.STARTING_CAPITAL) / CFG.STARTING_CAPITAL * 100
    @property
    def total_pts(self): return sum(t.pnl_pts or 0 for t in self.closed_trades)

    def _check_cooldown(self, direction: str) -> bool:
        now_e = time.monotonic()
        since_exit = now_e - self._last_exit_epoch
        last_r = self._last_exit_reason
        
        if not last_r:
            return False
        
        if ExitReason.is_dead_exit(last_r):
            if since_exit < CFG.POST_TIMEOUT_COOLDOWN:
                return True
            if direction == self._last_exit_direction and since_exit < CFG.POST_TIMEOUT_SAME_DIR_BLOCK:
                return True
        
        if ExitReason.is_sl_exit(last_r):
            if direction == self._last_exit_direction and since_exit < CFG.SL_SAME_DIR_COOLDOWN:
                return True
            consec_sl = sum(1 for t in self.closed_trades[-3:]
                            if t.exit_reason and ExitReason.is_sl_exit(t.exit_reason) 
                            and t.direction == direction)
            if consec_sl >= CFG.CONSEC_SL_THRESHOLD and direction == self._last_exit_direction:
                if since_exit < CFG.CONSEC_SL_BLOCK_TIME:
                    return True
        
        return False

    def enter(self, direction: str, strength: float, trigger: float,
              regime_name: str, confidence: float,
              straddle_signal: str = "", macd_signal: str = "") -> Optional[Trade]:
        with self._lock:
            if len(self.open_trades) >= CFG.MAX_OPEN: return None
            if time.monotonic() - self._last_epoch < CFG.TRADE_COOLDOWN: return None

            is_blocked = self._check_cooldown(direction)
            if is_blocked:
                return None

            snap = self.md.latest
            if snap is None: return None
            price = snap.atm_ce_ltp if direction == "CE" else snap.atm_pe_ltp
            if np.isnan(price) or price < CFG.MIN_OPTION_LTP:
                log.warning(f"Entry rejected: {direction} LTP={price}")
                return None

            sl_pts, tgt_pts, phase = get_dynamic_risk()
            sl = round(price - sl_pts, 2)
            tgt = round(price + tgt_pts, 2)
            now_m = time.monotonic()
            trade = Trade(
                id=self._nid, direction=direction, strike=snap.atm_strike,
                entry_price=round(price, 2),
                entry_time=datetime.now(IST).strftime("%H:%M:%S"),
                entry_epoch=now_m, stop_loss=sl, target=tgt, sl_pts=sl_pts, tgt_pts=tgt_pts,
                peak_price=price, strength_at_entry=round(strength, 2),
                trigger_at_entry=round(trigger, 2), regime_at_entry=regime_name,
                phase_at_entry=phase, straddle_signal_at_entry=straddle_signal,
                macd_signal_at_entry=macd_signal, confidence=round(confidence, 3),
            )
            self.trades.append(trade)
            self._nid += 1
            self._last_epoch = now_m
            self._save()

            macd_obj = self.straddle.macd_ce if direction == "CE" else self.straddle.macd_pe
            macd_str = macd_obj.status_str()
            strad_str = self.straddle.straddle_trend

            print_permanent(
                f"[bold green]🟢 ENTRY #{trade.id}[/bold green]  "
                f"[cyan]NIFTY {direction} {snap.atm_strike:.0f}[/cyan]"   # Fixed: was BANKNIFTY
                f"  @₹[bold]{price:.2f}[/bold]"
                f"  SL:₹{sl:.2f}(-{sl_pts:.0f}pt)"
                f"  TGT:₹{tgt:.2f}(+{tgt_pts:.0f}pt)"
                f"  [{phase}]  Straddle:{strad_str}  MACD:{macd_str}"
                f"  {datetime.now(IST).strftime('%H:%M:%S')}"
            )
            log.info(f"ENTER #{trade.id} {direction} {snap.atm_strike:.0f} @Rs{price:.2f} "
                     f"Straddle:{strad_str} MACD:{macd_str}")
            sound.play()
            return trade

    def check_exits(self) -> List[Tuple[Trade, str]]:
        with self._lock:
            return self._check_exits_locked()

    def _check_exits_locked(self) -> List[Tuple[Trade, str]]:
        snap = self.md.latest
        if snap is None: return []
        exits = []
        now = datetime.now(IST)

        for t in self.open_trades:
            if getattr(t, "_exiting", False): continue
            t._exiting = True
            try:
                if t.direction == "CE":
                    curr = snap.call_strikes.get(t.strike, StrikeData()).ltp
                    if (not curr or curr <= 0) and t.strike == snap.atm_strike:
                        curr = snap.atm_ce_ltp
                else:
                    curr = snap.put_strikes.get(t.strike, StrikeData()).ltp
                    if (not curr or curr <= 0) and t.strike == snap.atm_strike:
                        curr = snap.atm_pe_ltp

                if not curr or np.isnan(curr) or curr <= 0:
                    t._price_fail_count = getattr(t, "_price_fail_count", 0) + 1
                    if t._price_fail_count >= 5:
                        curr = t.entry_price
                        log.warning(f"#{t.id}: price lost → forced exit @Rs{curr:.2f}")
                    else:
                        t._exiting = False
                        continue
                else:
                    t._price_fail_count = 0

                if curr > t.peak_price:
                    t.peak_price = curr
                    if curr >= t.target:
                        t.target = round(curr + CFG.RIDE_MOMENTUM_EXTRA, 2)

                if curr - t.entry_price >= CFG.TRAIL_ACTIVATE_PTS:
                    floor = t.entry_price + CFG.TRAIL_MIN_LOCK_PTS
                    new_trail = max(round(t.peak_price - CFG.TRAIL_DISTANCE_PTS, 2), floor)
                    if t.trailing_sl is None or new_trail > t.trailing_sl:
                        t.trailing_sl = new_trail

                held = time.monotonic() - t.entry_epoch
                profit_now = curr - t.entry_price
                tsp = getattr(t, "_ticks_since_peak", 0)
                if curr < t.peak_price:
                    t._ticks_since_peak = tsp + 1
                else:
                    t._ticks_since_peak = 0

                straddle_holding = CFG.STRADDLE_HOLD_BONUS and self.straddle.should_hold_trade(t.direction)

                reason = None

                if getattr(t, "_price_fail_count", 0) >= 5:
                    reason = "PRICE LOST"
                elif curr <= t.stop_loss:
                    reason = "SL HIT"
                elif t.trailing_sl and curr <= t.trailing_sl:
                    reason = "TRAIL SL"
                elif curr >= t.target:
                    if straddle_holding and profit_now > 0:
                        t.target = round(curr + CFG.RIDE_MOMENTUM_EXTRA, 2)
                        log.info(f"#{t.id}: Target hit but straddle appreciating — extending to {t.target:.2f}")
                    else:
                        reason = "TARGET"

                if reason is None:
                    stale_window = CFG.QUICK_PROFIT_WINDOW_SEC * (2 if straddle_holding else 1)
                    stall_ticks = CFG.MOMENTUM_STALL_TICKS + (2 if straddle_holding else 0)
                    if (held >= stale_window and tsp >= stall_ticks and profit_now >= CFG.QUICK_PROFIT_PTS):
                        hold_str = " [straddle forced hold expired]" if straddle_holding else ""
                        reason = f"STALE EXIT (+{profit_now:.1f}pts){hold_str}"

                if reason is None:
                    max_hold = CFG.MAX_HOLD_SECONDS * (2 if straddle_holding else 1)
                    if held >= max_hold:
                        if profit_now >= CFG.QUICK_EXIT_MIN_PROFIT:
                            reason = f"HARD TIMEOUT (+{profit_now:.1f}pts at {held:.0f}s)"
                        elif profit_now >= 0:
                            reason = f"HARD TIMEOUT (flat {profit_now:+.1f}pts at {held:.0f}s)"

                if reason is None:
                    ct = now.replace(hour=CFG.MARKET_CLOSE_H, minute=CFG.MARKET_CLOSE_M, second=0, microsecond=0)
                    if now >= ct - timedelta(minutes=2):
                        reason = "MKT CLOSE"

                if reason:
                    t.exit_price = round(curr, 2)
                    t.exit_time = now.strftime("%H:%M:%S")
                    t.exit_reason = reason
                    t.pnl_pts = round(curr - t.entry_price, 2)
                    t.pnl_pct = round(t.pnl_pts / t.entry_price * 100, 2)
                    t.status = "WIN" if t.pnl_pts >= 0 else "LOSS"
                    self.capital = round(self.capital * (1 + t.pnl_pct / 100), 2)
                    self.circuit.record_trade(t.pnl_pts)
                    self._last_exit_reason = reason
                    self._last_exit_direction = t.direction
                    self._last_exit_epoch = time.monotonic()
                    self._save()

                    pts = t.pnl_pts or 0
                    emoji = "✅" if pts >= 0 else "❌"
                    col = "green" if pts >= 0 else "red"
                    print_permanent(
                        f"[bold {col}]{emoji} EXIT  #{t.id}[/bold {col}]  "
                        f"[cyan]NIFTY {t.direction} {t.strike:.0f}[/cyan]"
                        f"  Entry:₹{t.entry_price:.2f} → Exit:₹{t.exit_price:.2f}"
                        f"  [{col}]{pts:+.1f}pts ({t.pnl_pct:+.1f}%)[/{col}]"
                        f"  [{reason}]  Capital:₹{self.capital:,.0f}"
                        f"  {t.exit_time}"
                    )
                    log.info(f"EXIT #{t.id} {t.direction} @Rs{curr:.2f} {pts:+.1f}pts ({reason})")
                    sound.play()
                    exits.append((t, reason))
            finally:
                t._exiting = False
        return exits


# ─────────────────────────────────────────────────────────────────────────────
# EXIT WATCHDOG
# ─────────────────────────────────────────────────────────────────────────────
class ExitWatchdog:
    """Ensures the signal loop wakes up at least every 0.5s during open trades,
    preventing exits from being delayed by a quiet market (no incoming ticks).
    
    Does NOT call check_exits() directly — that would race with the signal loop
    since PaperTrader._lock is not reentrant and the signal loop holds it.
    """
    def __init__(self, trader: PaperTrader, md: MarketData):
        self.trader = trader; self.md = md; self._running = True

    def start(self):
        threading.Thread(target=self._run, daemon=True, name="ExitWatchdog").start()

    def stop(self):
        self._running = False

    def _run(self):
        while self._running:
            try:
                if self.trader.open_trades:
                    # Poke the signal loop to wake up and run check_exits()
                    _NEW_TICK_EVENT.set()
            except Exception as e:
                log.error(f"Watchdog: {e}")
            time.sleep(0.5)


# ─────────────────────────────────────────────────────────────────────────────
# DASHBOARD (unchanged except events size already 500)
# ─────────────────────────────────────────────────────────────────────────────
class Dashboard:
    def __init__(self, md, trader, strength, sr, regime, circuit, ws_state, straddle, oi_tracker):
        self.md = md; self.trader = trader; self.strength = strength
        self.sr = sr; self.regime = regime; self.circuit = circuit
        self.ws_state = ws_state; self.straddle = straddle; self.oi_tracker = oi_tracker
        self.status = "Starting..."
        self.trig_score = 0.0; self.trig_dir = "NONE"
        self.trig_reasons: List[str] = []
        self.trig_confirmed = False
        self.blocked = ""
        self.bypass_info = ""
        self.events: deque = deque(maxlen=500)
        self.gate_counts = {k: 0 for k in ["circuit", "dirty", "str_low", "dom_weak", "slope_fall", "trig_no", "trig_dir"]}
        self._total_eval_ticks = 0

    def event(self, msg: str):
        self.events.appendleft(f"[{datetime.now(IST).strftime('%H:%M:%S')}] {msg}")

    def render(self):
        return self._rich() if RICH else self._plain()

    def _rich(self):
        s = self.md.latest
        sl_pts, tgt_pts, phase = get_dynamic_risk()
        cb_ok, cb_r = self.circuit.can_trade()
        ws_lag = (time.monotonic() - self.ws_state.spot_ts) * 1000 if self.ws_state.spot_ts else 9999
        ws_col = "green" if ws_lag < 3000 else "red"
        rc = {"TRENDING": "bold green", "VOLATILE": "bold yellow", "SIDEWAYS": "cyan",
              "EXPIRY": "bold magenta", "WARMUP": "dim", "NORMAL": "white"}.get(self.regime.regime, "white")

        g = Table.grid(padding=0)
        g.add_column()

        now_str = datetime.now(IST).strftime("%H:%M:%S")
        cap_col = "green" if self.trader.capital >= CFG.STARTING_CAPITAL else "red"
        day_col = "green" if self.circuit.daily_pts >= 0 else "red"
        cb_str = (f"[bold red]🛑 {cb_r}[/bold red]" if not cb_ok else
                  f"[{day_col}]Day:{self.circuit.daily_pts:+.1f}pts[/{day_col}]")
        header = (
            f"[bold cyan]NIFTY v7[/bold cyan]  [{rc}]{self.regime.regime}[/{rc}]"
            f"  {phase} SL:{sl_pts:.0f}/TGT:{tgt_pts:.0f}"
            f"  [{ws_col}]WS:{ws_lag:.0f}ms[/{ws_col}]"
            f"  [{cap_col}]Capital:₹{self.trader.capital:,.0f}[/{cap_col}]"
            f"  {cb_str}"
            f"  {self.trader.wins}W/{self.trader.losses}L {self.trader.win_rate:.0f}%"
            f"  [dim]{now_str} | exp:{CFG.ws_expiry()}[/dim]"
        )
        if s:
            spot_line = (
                f"Spot:[bold]{s.spot:.2f}[/bold]"
                f"  ATM:{s.atm_strike:.0f}"
                f"  CE:₹[green]{s.atm_ce_ltp:.2f}[/green]"
                f"  PE:₹[red]{s.atm_pe_ltp:.2f}[/red]"
                f"  PCR:{s.pcr:.3f}" if not np.isnan(s.pcr) else "PCR:—"
            )
            if not np.isnan(s.iv_call):
                spot_line += f"  IV:{s.iv_call*100:.1f}/{s.iv_put*100:.1f}"
            if not np.isnan(s.max_pain):
                spot_line += f"  MaxPain:{s.max_pain:.0f}"
            spot_line += f"  {'[green]LIVE[/green]' if s.is_clean else '[red]STALE[/red]'}"
        else:
            spot_line = "[dim]Waiting for data...[/dim]"

        g.add_row(Panel(f"{header}\n{spot_line}", border_style="cyan", padding=(0, 1)))

        ot = self.trader.open_trades
        if ot:
            t = ot[0]
            lp = t.entry_price; pts = 0.0; pnl_col = "white"
            if s:
                cp = (s.call_strikes.get(t.strike, StrikeData()).ltp if t.direction == "CE"
                      else s.put_strikes.get(t.strike, StrikeData()).ltp)
                if (not cp or cp <= 0) and t.strike == s.atm_strike:
                    cp = s.atm_ce_ltp if t.direction == "CE" else s.atm_pe_ltp
                if cp and cp > 0 and not np.isnan(cp):
                    lp = cp; pts = cp - t.entry_price
                    pnl_col = "green" if pts >= 0 else "red"

            tc = "green" if t.direction == "CE" else "red"
            held = int(time.monotonic() - t.entry_epoch)
            tsl = f"₹{t.trailing_sl:.2f}" if t.trailing_sl else "—"
            straddle_hold = "🔒 HOLD" if self.straddle.should_hold_trade(t.direction) else ""
            macd_obj = self.straddle.macd_ce if t.direction == "CE" else self.straddle.macd_pe

            trade_body = (
                f"[bold {tc}]{'🟢' if t.direction=='CE' else '🔴'} #{t.id}  "
                f"NIFTY {t.direction} {t.strike:.0f}[/bold {tc}]\n"
                f"Entry:₹{t.entry_price:.2f}  "
                f"Now:₹{lp:.2f}  "
                f"[bold {pnl_col}]P&L: {pts:+.1f}pts ({pts/t.entry_price*100:+.1f}%)[/bold {pnl_col}]  "
                f"Peak:₹{t.peak_price:.2f}  Held:{held}s\n"
                f"SL:₹{t.stop_loss:.2f}(-{t.sl_pts:.0f}pt)  "
                f"TGT:₹{t.target:.2f}(+{t.tgt_pts:.0f}pt)  "
                f"Trail:{tsl}  "
                f"[{phase}]  "
                f"Straddle:[yellow]{self.straddle.straddle_trend}[/yellow] {straddle_hold}  "
                f"MACD:{macd_obj.status_str()}"
            )
            g.add_row(Panel(trade_body, title="⚡ LIVE TRADE", border_style=f"bold {tc}", padding=(0, 1)))
        else:
            dd, dv = self.strength.dominant()
            dc = "green" if dd == "CE" else "red"
            rp = min(dv / CFG.STRENGTH_TRADE_THRESHOLD * 100, 100)
            strad_str = self.straddle.straddle_trend
            strad_col = "yellow" if strad_str == "APPRECIATING" else "dim"
            oi_col = "green" if self.oi_tracker.oi_signal == "CE" else ("red" if self.oi_tracker.oi_signal == "PE" else "dim")
            cd_left = max(0, CFG.TRADE_COOLDOWN - (time.monotonic() - self.trader._last_epoch))
            bypass_on = (self.straddle.appreciation_strength >= CFG.STRONG_STRADDLE_SCORE or
                         self.straddle.macd_cross_signal("CE") or self.straddle.macd_cross_signal("PE") or
                         self.oi_tracker.oi_score >= 0.25)
            bypass_col = "yellow" if bypass_on else "dim"
            wait_info = (
                f"[{dc}]{dd}[/{dc}] strength [{dc}]{dv:.2f}[/{dc}]/{CFG.STRENGTH_TRADE_THRESHOLD:.1f} ({rp:.0f}%)  "
                f"Straddle:[{strad_col}]{strad_str}[/{strad_col}] (ATM:{self.straddle.last_straddles.get(0,0):.1f} {self.straddle.straddle_arrows.get(0,'~')})"
                f"  OI:[{oi_col}]{self.oi_tracker.oi_signal}({self.oi_tracker.oi_score:.2f})[/{oi_col}]"
                f"  MACD CE:{self.straddle.macd_ce.status_str()} PE:{self.straddle.macd_pe.status_str()}  "
                f"  [{bypass_col}]Bypass:{'ACTIVE' if bypass_on else 'off'}[/{bypass_col}]"
            )
            if cd_left > 0:
                wait_info += f"  [yellow]Cooldown:{cd_left:.0f}s[/yellow]"
            if self.blocked:
                wait_info += f"\n[yellow]Blocks: {self.blocked[:80]}[/yellow]"
            if self.bypass_info:
                wait_info += f"  [yellow]Bypassed: {self.bypass_info}[/yellow]"
            g.add_row(Panel(wait_info, title="⏳ WAITING FOR SETUP", border_style="dim", padding=(0, 1)))

        atm_s = self.straddle.last_straddles.get(0, 0)
        atm1_s = self.straddle.last_straddles.get(1, 0)
        atm_1_s = self.straddle.last_straddles.get(-1, 0)
        arrow0 = self.straddle.straddle_arrows.get(0, "~")
        arrow1 = self.straddle.straddle_arrows.get(1, "~")
        arrow_1 = self.straddle.straddle_arrows.get(-1, "~")
        appr_col = "bold yellow" if self.straddle.appreciating else "dim"
        trend_str = self.straddle.straddle_trend
        ce_macd_str = self.straddle.macd_ce.status_str()
        pe_macd_str = self.straddle.macd_pe.status_str()
        strad_line = (
            f"[dim]ATM-1:[/dim] {atm_1_s:.1f} {arrow_1}  "
            f"[bold]ATM: {atm_s:.1f} {arrow0}[/bold]  "
            f"[dim]ATM+1:[/dim] {atm1_s:.1f} {arrow1}  "
            f"│  [{appr_col}]{trend_str}  score:{self.straddle.appreciation_strength:.2f}  dir:{self.straddle.appreciation_dir}[/{appr_col}]  "
            f"│  MACD CE:{ce_macd_str}  PE:{pe_macd_str}"
        )
        g.add_row(Panel(strad_line, title="📊 STRADDLE MONITOR", border_style="yellow", padding=(0, 1)))

        oi_line = self.oi_tracker.dashboard_lines(s.atm_strike if s else np.nan)
        oi_signal_col = "green" if self.oi_tracker.oi_signal == "CE" else ("red" if self.oi_tracker.oi_signal == "PE" else "dim")
        unwind_parts = []
        if self.oi_tracker.ce_unwind_strikes:
            unwind_parts.append(f"[green]CE unwind@{[int(x) for x in sorted(self.oi_tracker.ce_unwind_strikes)[:2]]}→bullish[/green]")
        if self.oi_tracker.pe_unwind_strikes:
            unwind_parts.append(f"[red]PE unwind@{[int(x) for x in sorted(self.oi_tracker.pe_unwind_strikes)[:2]]}→bearish[/red]")
        if self.oi_tracker.ce_build_strikes:
            unwind_parts.append(f"[dim]CE build@{[int(x) for x in sorted(self.oi_tracker.ce_build_strikes)[:2]]}[/dim]")
        if self.oi_tracker.pe_build_strikes:
            unwind_parts.append(f"[dim]PE build@{[int(x) for x in sorted(self.oi_tracker.pe_build_strikes)[:2]]}[/dim]")
        unwind_str = "  ".join(unwind_parts) if unwind_parts else "[dim]no significant OI flow[/dim]"
        g.add_row(Panel(
            f"{oi_line}\n{unwind_str}",
            title="🔢 NEARBY OI FLOW (ATM±2)", border_style="cyan", padding=(0, 1)
        ))

        if s:
            cap = CFG.STRENGTH_CAP
            ce = self.strength.ce_strength; pe = self.strength.pe_strength
            w = 16
            ce_n = min(int(ce / cap * w), w); pe_n = min(int(pe / cap * w), w)
            bar = (f"CE [green]{'█'*ce_n}{'░'*(w-ce_n)}[/green] {ce:.2f}"
                   f"  |  {pe:.2f} [red]{'█'*pe_n}{'░'*(w-pe_n)}[/red] PE")
            dd, dv = self.strength.dominant()
            dc = "green" if dd == "CE" else "red"
            dom_ok = "✓" if self.strength.dominance_clear() else "✗"
            slope_ok = "✓" if self.strength.slope_ok() else "↓"
            tc = "green" if self.trig_confirmed else "dim"
            sig_str = (
                f"{bar}  │  "
                f"Dom:[bold {dc}]{dd} {dv:.2f}[/bold {dc}] {dom_ok}  Slope:{slope_ok}  "
                f"Trig:[{tc}]{self.trig_score:.2f} {self.trig_dir}{'✓' if self.trig_confirmed else ''}[/{tc}]"
            )
            if self.trig_reasons:
                sig_str += f"  [dim]{' | '.join(self.trig_reasons[:2])[:60]}[/dim]"
            g.add_row(Panel(sig_str, title="💪 STRENGTH & SIGNAL", border_style="magenta", padding=(0, 1)))

        closed = self.trader.closed_trades[-5:]
        if closed:
            rows = []
            for t in reversed(closed):
                pts = t.pnl_pts or 0
                pc = "green" if pts >= 0 else "red"
                em = "✅" if pts >= 0 else "❌"
                rows.append(
                    f"{em}#{t.id} [{pc}]{t.direction} {t.strike:.0f} "
                    f"₹{t.entry_price:.1f}→₹{t.exit_price or 0:.1f} "
                    f"{pts:+.1f}pt[/{pc}] [{t.exit_reason or '?'}] {t.exit_time or ''}"
                )
            total_pts = self.trader.total_pts
            tot_col = "green" if total_pts >= 0 else "red"
            session_line = f"[{tot_col}]Session: {total_pts:+.1f}pts  Return:{self.trader.total_return:+.2f}%[/{tot_col}]"
            g.add_row(Panel(
                "  ".join(rows[:3]) + "\n" + "  ".join(rows[3:]) + "\n" + session_line,
                title=f"📋 RECENT TRADES ({len(self.trader.closed_trades)} total)",
                border_style="blue", padding=(0, 1)
            ))

        g.add_row(Text(
            f"  Tick:{self.md.ticks} | {self.status} | Entries/exits printed above this dashboard",
            style="dim"
        ))
        return g

    def _plain(self):
        s = self.md.latest
        sl_pts, tgt_pts, phase = get_dynamic_risk()
        lines = ["=" * 80, f"  NIFTY v7.0 | {self.regime.regime} | {phase}", "=" * 80]
        if s:
            lines.append(f"  Spot:{s.spot:.2f} ATM:{s.atm_strike:.0f} CE:₹{s.atm_ce_ltp:.2f} PE:₹{s.atm_pe_ltp:.2f} PCR:{s.pcr:.3f}")
        lines.append(f"  Straddle: ATM={self.straddle.last_straddles.get(0,0):.1f} {self.straddle.straddle_arrows.get(0,'~')} | {self.straddle.straddle_trend}")
        lines.append(f"  MACD CE:{self.straddle.macd_ce.status_str()} PE:{self.straddle.macd_pe.status_str()}")
        for t in self.trader.open_trades:
            cp = s.atm_ce_ltp if t.direction == "CE" else s.atm_pe_ltp if s else t.entry_price
            pts = (cp - t.entry_price) if cp else 0
            lines.append(f"  ⚡ LIVE: {t.direction} {t.strike:.0f} @₹{t.entry_price:.2f} Now:₹{cp:.2f} P&L:{pts:+.1f}pts")
        lines.append(f"  Capital:₹{self.trader.capital:,.0f}  Day:{self.circuit.daily_pts:+.1f}pts | {self.status}")
        for t in list(reversed(self.trader.closed_trades))[:5]:
            pts = t.pnl_pts or 0
            lines.append(f"  {'✅' if pts>=0 else '❌'} #{t.id} {t.direction} {pts:+.1f}pt [{t.exit_reason}] {t.exit_time}")
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# MARKET HOURS
# ─────────────────────────────────────────────────────────────────────────────
def in_safe_hours() -> Tuple[bool, str]:
    now = datetime.now(IST)
    if now.weekday() >= 5: return False, "Weekend"
    o = now.replace(hour=CFG.MARKET_OPEN_H, minute=CFG.MARKET_OPEN_M, second=0, microsecond=0)
    c = now.replace(hour=CFG.MARKET_CLOSE_H, minute=CFG.MARKET_CLOSE_M, second=0, microsecond=0)
    if now < o: return False, "Pre-market"
    if now > c + timedelta(minutes=5): return False, "Closed"
    if now < o + timedelta(minutes=CFG.AVOID_FIRST_MINS): return False, f"First {CFG.AVOID_FIRST_MINS}min"
    if now > c - timedelta(minutes=CFG.AVOID_LAST_MINS): return False, f"Last {CFG.AVOID_LAST_MINS}min"
    return True, "LIVE"


def in_market_window() -> Tuple[bool, str]:
    now = datetime.now(IST)
    if now.weekday() >= 5: return False, "Weekend"
    o = now.replace(hour=CFG.MARKET_OPEN_H, minute=CFG.MARKET_OPEN_M, second=0, microsecond=0)
    c = now.replace(hour=CFG.MARKET_CLOSE_H, minute=CFG.MARKET_CLOSE_M, second=0, microsecond=0)
    return (True, "Open") if o <= now <= c + timedelta(minutes=5) else (False, "Outside hours")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    global _live_handle
    CFG.validate()

    print("\n" + "=" * 72)
    print("  NIFTY OPTIONS ENGINE — TIGHTER EDITION")
    print("  Event-driven | Queue-based ticks | IV outside lock | Debounced subs")
    print("=" * 72)
    print(f"  Expiry  : {CFG.EXPIRY_DATE}  WS:{CFG.ws_expiry()}")
    print(f"  Instrument: {CFG.STOCK_CODE} | Step:₹{CFG.STRIKE_STEP} | Lot:{CFG.LOT_SIZE}")
    print(f"  Risk    : Morning {CFG.SL_MORNING:.0f}/{CFG.TGT_MORNING:.0f}"
          f" | Mid {CFG.SL_MIDDAY:.0f}/{CFG.TGT_MIDDAY:.0f}"
          f" | PM {CFG.SL_AFTERNOON:.0f}/{CFG.TGT_AFTERNOON:.0f}")
    print(f"  Log     : {CFG.LOG_FILE}  |  Trades: {CFG.TRADE_LOG}")
    print("=" * 72)

    breeze = BreezeConnect(api_key=l.api_key)
    breeze.generate_session(api_secret=l.api_secret, session_token=l.session_key)

    print("  Validating session...")
    try:
        r = breeze.get_quotes(stock_code=CFG.STOCK_CODE, exchange_code="NFO",
                              product_type="Futures", expiry_date=CFG.rest_expiry(),
                              right="Others", strike_price="0")
        if r.get("Status") != 200 or not r.get("Success"):
            r2 = breeze.get_quotes(stock_code="NIFTY", exchange_code="NSE")
            if r2.get("Status") != 200:
                print(f"  ✗ Session invalid: {r}")
                sys.exit(1)
    except Exception as e:
        print(f"  ✗ Session check failed: {e}")
        sys.exit(1)
    print(f"  ✓ Session valid")

    ws_state = LiveMarketState()
    ws_mgr = WebSocketManager(breeze, ws_state)
    print("  Connecting WebSocket...")
    ws_mgr.connect()
    ws_mgr.subscribe_spot()
    print(f"  ✓ WebSocket connected")

    tick_proc = TickProcessor(ws_state)
    tick_proc.start()
    print(f"  ✓ TickProcessor running (queue size: {CFG.TICK_QUEUE_SIZE})")

    print("  Waiting for first WS spot tick (event-driven)...")
    _NEW_TICK_EVENT.wait(timeout=10.0)
    _NEW_TICK_EVENT.clear()

    if np.isnan(ws_state.spot) or ws_state.spot <= 0:
        print(f"  ⚠ WS spot not received in 8s — bootstrapping via REST")
        bootstrap_oi(breeze, ws_state)
    else:
        print(f"  ✓ WS spot: {ws_state.spot:.2f}")
        bootstrap_oi(breeze, ws_state)

    atm_init = round(ws_state.spot / CFG.STRIKE_STEP) * CFG.STRIKE_STEP
    print(f"  Subscribing option feeds (ATM={atm_init:.0f} ± {CFG.NUM_STRIKES}×{CFG.STRIKE_STEP})...")
    ws_mgr.subscribe_strikes(atm_init)
    print(f"  ✓ Subscribed {len(ws_mgr._subscribed)} feeds")

    md = MarketData()
    sr = SRMemory()
    regime = RegimeDetector()
    strength = StrengthAccumulator()
    straddle = StraddleTracker()
    oi_tracker = NearbyOITracker()
    trigger = TriggerDetector()
    circuit = CircuitBreaker()
    trader = PaperTrader(md, circuit, straddle)
    dash = Dashboard(md, trader, strength, sr, regime, circuit, ws_state, straddle, oi_tracker)
    watchdog = ExitWatchdog(trader, md)
    watchdog.start()

    print(f"\n  Engine running. All entries/exits printed above the dashboard.")
    print("  " + "─" * 70 + "\n")
    time.sleep(1)

    running_event = threading.Event()
    running_event.set()

    def management_thread():
        expiry_check_count = 0
        while running_event.is_set():
            try:
                ws_mgr.reconnect_if_needed()
                circuit.check_reset()
                ws_mgr.check_resubscribe(ws_state.spot)
                
                expiry_check_count += 1
                if expiry_check_count % 15 == 0:
                    if CFG.check_and_rollover_expiry():
                        log.warning("Expiry rolled — forcing immediate resubscription")
                        if not np.isnan(ws_state.spot):
                            current_atm = round(ws_state.spot / CFG.STRIKE_STEP) * CFG.STRIKE_STEP
                            ws_mgr.subscribe_strikes(current_atm)
            except Exception as e:
                log.debug(f"Management thread: {e}")
            time.sleep(2.0)

    mgmt_t = threading.Thread(target=management_thread, name="Management", daemon=True)
    mgmt_t.start()

    def signal_loop():
        consec_errors = 0
        error_backoff_ms = 0
        
        while running_event.is_set():
            try:
                fired = _NEW_TICK_EVENT.wait(timeout=CFG.SIGNAL_TICK_SEC)
                if fired:
                    _NEW_TICK_EVENT.clear()

                market_ok, market_reason = in_market_window()

                snap = ws_state.snapshot()
                snap = md.ingest(snap)

                if snap is None:
                    dash.status = (f"Pre-market | {market_reason} | WS:{ws_state.tick_count} ticks"
                                   if not market_ok else "Waiting for WS data...")
                    continue
                q_size = _TICK_Q.qsize()
                q_percent = (q_size / CFG.TICK_QUEUE_SIZE) * 100 if CFG.TICK_QUEUE_SIZE > 0 else 0
                if q_percent > 80:
                    drop_str = f" | DROPPED: {_DROPPED_TICKS}" if _DROPPED_TICKS > 0 else ""
                    lag_str = f"⚠️ Q:{q_size}/{CFG.TICK_QUEUE_SIZE} ({q_percent:.0f}%){drop_str}"
                    log.warning(f"Tick queue filling up: {q_percent:.0f}% — yielding {CFG.WS_QUEUE_BACKPRESSURE_YIELD_MS}ms to let processor drain")
                    time.sleep(CFG.WS_QUEUE_BACKPRESSURE_YIELD_MS / 1000.0)
                else:
                    lag_str = f"Q:{q_size}" if q_size > 10 else ""
                dash.status = f"Tick {md.ticks} | {snap.spot:.2f} {lag_str}"

                regime.update(md)
                sr.update(snap)
                strength.update(md, sr, regime, snap.is_clean)
                straddle.update(snap)
                oi_tracker.update(snap)

                if not market_ok:
                    dash.status = f"Pre-market {snap.spot:.2f}"
                    continue

                exits = trader.check_exits()
                for t, reason in exits:
                    trigger.reset()
                    em = "✅" if (t.pnl_pts or 0) >= 0 else "❌"
                    dash.event(f"{em} #{t.id} {t.direction} {t.pnl_pts:+.1f}pts ({reason})")

                ts, td, tr, tc = trigger.detect(md, sr, regime, straddle, oi_tracker)
                dash.trig_score = ts; dash.trig_dir = td
                dash.trig_reasons = tr; dash.trig_confirmed = tc

                safe, sr_ = in_safe_hours()
                dash.blocked = ""

                if safe and len(trader.open_trades) < CFG.MAX_OPEN and md.ticks >= CFG.WARMUP_TICKS:
                    dash._total_eval_ticks += 1
                    dd, dv = strength.dominant()

                    straddle_strong = straddle.appreciation_strength >= CFG.STRONG_STRADDLE_SCORE
                    macd_cross_fired = (straddle.macd_cross_signal("CE") or
                                        straddle.macd_cross_signal("PE"))
                    oi_strong = oi_tracker.oi_score >= 0.35 and oi_tracker.oi_signal != "NEUTRAL"  # was 0.25
                    bypass_active = CFG.STRONG_SIGNAL_BYPASS and (
                        straddle_strong or macd_cross_fired or oi_strong
                    )
                    str_threshold = CFG.STRONG_SIGNAL_STR_OVERRIDE if bypass_active else CFG.STRENGTH_TRADE_THRESHOLD

                    hard_blocked = []
                    cb_ok, cb_r = circuit.can_trade()
                    if not cb_ok:
                        hard_blocked.append(f"🛑{cb_r}"); dash.gate_counts["circuit"] += 1
                    if not snap.is_clean:
                        hard_blocked.append("Stale"); dash.gate_counts["dirty"] += 1

                    soft_blocked = []
                    bypass_overrides = []

                    if dv < str_threshold:
                        if bypass_active and dv >= CFG.STRONG_SIGNAL_STR_OVERRIDE:
                            bypass_overrides.append(f"Str{dv:.1f}→bypass")
                        else:
                            soft_blocked.append(f"Str{dv:.1f}<{str_threshold:.1f}"); dash.gate_counts["str_low"] += 1

                    dom_weak = not strength.dominance_clear()
                    if dom_weak:
                        if bypass_active and CFG.BYPASS_ALLOWS_WEAK_DOM:
                            bypass_overrides.append("Dom→bypass")
                        else:
                            soft_blocked.append("Dom?"); dash.gate_counts["dom_weak"] += 1

                    slope_bad = not strength.slope_ok()
                    if slope_bad:
                        if bypass_active and CFG.BYPASS_ALLOWS_SLOPE_FALL:
                            bypass_overrides.append("Slope→bypass")
                        else:
                            soft_blocked.append("Slope↓"); dash.gate_counts["slope_fall"] += 1

                    if not tc:
                        soft_blocked.append("Trig?"); dash.gate_counts["trig_no"] += 1

                    # ── Straddle mandatory gate ───────────────────────────────
                    # Score must meet threshold. The trend label ("APPRECIATING")
                    # alone does NOT satisfy this — it was allowing low-score
                    # entries through whenever the label happened to be set.
                    straddle_gate_ok = straddle.appreciation_strength >= CFG.STRADDLE_MANDATORY_MIN_SCORE
                    if not straddle_gate_ok:
                        if bypass_active and straddle_strong:
                            bypass_overrides.append("Strad→bypass")
                        else:
                            soft_blocked.append(f"Strad{straddle.appreciation_strength:.2f}<{CFG.STRADDLE_MANDATORY_MIN_SCORE:.2f}")
                            dash.gate_counts.setdefault("strad_low", 0)
                            dash.gate_counts["strad_low"] += 1

                    straddle_dir_ok = (straddle.appreciation_dir == td or
                                       straddle.appreciation_dir == "BOTH" or
                                       straddle.appreciation_dir == "NONE")
                    if td != dd and not (bypass_active and straddle_dir_ok and straddle_strong):
                        soft_blocked.append(f"{td}≠{dd}"); dash.gate_counts["trig_dir"] += 1
                    elif td != dd and bypass_active and straddle_strong and straddle_dir_ok:
                        dd = td
                        bypass_overrides.append(f"Dir:{td}←straddle")

                    all_blocked = hard_blocked + soft_blocked
                    dash.blocked = " ".join(all_blocked)
                    if bypass_overrides:
                        dash.bypass_info = " | ".join(bypass_overrides)
                    else:
                        dash.bypass_info = ""

                    if hard_blocked:
                        log.warning(f"Entry hard-blocked: {' '.join(hard_blocked)}")
                    elif soft_blocked:
                        log.debug(f"Entry blocked (soft): {' '.join(soft_blocked)}")
                    else:
                        conf = min(dv / CFG.STRENGTH_CAP, 1.0)
                        strad_sig = f"{straddle.straddle_trend}/{straddle.appreciation_dir}"
                        macd_sig = f"CE:{straddle.macd_ce.status_str()} PE:{straddle.macd_pe.status_str()}"
                        oi_sig = f"OI:{oi_tracker.oi_signal}({oi_tracker.oi_score:.2f})"
                        entry_context = f"{strad_sig} | {macd_sig} | {oi_sig}"
                        if bypass_overrides:
                            entry_context += f" | BYPASS:{','.join(bypass_overrides)}"
                        trade = trader.enter(dd, dv, ts, regime.regime, conf,
                                             straddle_signal=strad_sig, macd_signal=macd_sig)
                        if trade:
                            dash.event(
                                f"🔔 #{trade.id} {dd} {trade.strike:.0f}"
                                f" @₹{trade.entry_price:.2f} | {entry_context[:80]}"
                            )
                            if bypass_overrides:
                                log.info(f"Entry via BYPASS: {' '.join(bypass_overrides)}")
                if not safe:
                    dash.status += f" | {sr_}"
                consec_errors = 0
                error_backoff_ms = 0

            except Exception as e:
                consec_errors += 1
                error_backoff_ms = min(CFG.SIGNAL_LOOP_ERROR_BACKOFF_BASE_MS * (2 ** (consec_errors - 1)), 10000)
                
                if consec_errors > CFG.SIGNAL_LOOP_MAX_CONSEC_ERRORS:
                    log.critical(f"Signal loop {consec_errors} consecutive errors — circuit breaking for 10s")
                    time.sleep(10.0)
                    consec_errors = 0
                    error_backoff_ms = 0
                else:
                    log.error(f"Signal loop error #{consec_errors}: {e}", exc_info=True)
                    dash.status = f"Err #{consec_errors}: {str(e)[:40]} (backoff:{error_backoff_ms}ms)"
                    time.sleep(error_backoff_ms / 1000.0)

    thread = threading.Thread(target=signal_loop, daemon=True, name="SignalLoop")
    thread.start()

    try:
        if RICH:
            with Live(dash.render(), console=console, refresh_per_second=2,
                      screen=False, vertical_overflow="visible") as live:
                _live_handle = live
                while running_event.is_set():
                    live.update(dash.render())
                    time.sleep(0.5)
        else:
            while running_event.is_set():
                os.system("cls" if os.name == "nt" else "clear")
                print(dash.render())
                time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        running_event.clear()
        _live_handle = None
        tick_proc.stop()
        watchdog.stop()
        ws_mgr.disconnect()
        sound.stop()
        log.info("Waiting for management, signal, and tick processor threads to finish...")
        if mgmt_t and mgmt_t.is_alive():
            mgmt_t.join(timeout=2.0)
            if mgmt_t.is_alive():
                log.warning("Management thread did not finish within 2s")
        
        if thread and thread.is_alive():
            thread.join(timeout=2.0)
            if thread.is_alive():
                log.warning("Signal loop thread did not finish within 2s")
        
        if tick_proc._thread and tick_proc._thread.is_alive():
            tick_proc._thread.join(timeout=2.0)
            if tick_proc._thread.is_alive():
                log.warning("TickProcessor thread did not finish within 2s")
        
        trader._save()
        
        q_proc = tick_proc.processed
        q_drop = _TICK_Q.qsize()
        dropped = _DROPPED_TICKS
        print(f"\n{'='*72}")
        print(f"  FINAL SUMMARY — NIFTY TIGHTER SESSION")
        print(f"{'='*72}")
        print(f"  Capital : ₹{trader.capital:,.2f}  Return: {trader.total_return:+.2f}%"
              f"  Pts: {trader.total_pts:+.1f}")
        print(f"  Trades  : {len(trader.closed_trades)} total ({trader.wins}W/{trader.losses}L)  WR: {trader.win_rate:.0f}%")
        print(f"  Ticks   : {q_proc} processed | {dropped} dropped | {q_drop} unprocessed in queue at shutdown")
        print(f"\n  ALL TRADES:")
        for t in trader.closed_trades:
            pts = t.pnl_pts or 0
            sym = "✅" if pts >= 0 else "❌"
            print(f"  {sym} #{t.id:3d} {t.direction} {t.strike:.0f}"
                  f"  in:₹{t.entry_price:.2f} out:₹{t.exit_price or '?'}"
                  f"  {pts:+.1f}pts ({t.pnl_pct or 0:+.1f}%)"
                  f"  [{t.exit_reason}]  Straddle:{t.straddle_signal_at_entry}"
                  f"  {t.entry_time}→{t.exit_time or '?'}")
        print(f"\n  Log: {CFG.LOG_FILE}  |  Trades: {CFG.TRADE_LOG}")


if __name__ == "__main__":
    main()