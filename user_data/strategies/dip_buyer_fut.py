import json
import time
from pathlib import Path

from pandas import DataFrame

import talib.abstract as ta
from freqtrade.enums import RunMode
from freqtrade.strategy import IStrategy


class DipBuyerFut(IStrategy):
    """DipBuyer for Binance futures at 1x leverage: long the oversold dip in an uptrend,
    short the overbought spike in a downtrend (mirror rule). Timeframe comes from --timeframe.
    shortcut: fixed % target/stop for every timeframe, tune per timeframe only after it shows an edge.
    """

    INTERFACE_VERSION = 3
    timeframe = "1h"
    can_short = True
    startup_candle_count = 220

    minimal_roi = {"0": 0.015}
    stoploss = -0.05
    use_exit_signal = True

    RSI_BUY = 40
    RSI_SELL = 60
    shorts_enabled = True  # set False to test long-only on the same data

    def leverage(self, pair, current_time, current_rate, proposed_leverage, max_leverage, entry_tag, side, **kwargs):
        return 1.0  # no leverage

    def confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force, current_time,
                            entry_tag, side, **kwargs) -> bool:
        # news_watch.py writes this file on risky headlines; skip new entries until block_until.
        # Only live/dry-run: in backtests the file's wall-clock time would wrongly block history.
        if self.dp.runmode not in (RunMode.LIVE, RunMode.DRY_RUN):
            return True
        try:
            sig = json.loads((Path(self.config["user_data_dir"]) / "news_signal.json").read_text())
            return time.time() >= sig.get("block_until", 0)
        except Exception:
            return True

    def populate_indicators(self, df: DataFrame, metadata: dict) -> DataFrame:
        df["rsi"] = ta.RSI(df, timeperiod=14)
        bb = ta.BBANDS(df, timeperiod=20, nbdevup=2.0, nbdevdn=2.0)
        df["bb_lower"], df["bb_mid"], df["bb_upper"] = bb["lowerband"], bb["middleband"], bb["upperband"]
        df["ema200"] = ta.EMA(df, timeperiod=200)
        return df

    def populate_entry_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df.loc[(df["rsi"] < self.RSI_BUY) & (df["close"] < df["bb_lower"])
               & (df["close"] > df["ema200"]) & (df["volume"] > 0),
               ["enter_long", "enter_tag"]] = (1, "oversold_dip")
        if self.shorts_enabled:
            df.loc[(df["rsi"] > self.RSI_SELL) & (df["close"] > df["bb_upper"])
                   & (df["close"] < df["ema200"]) & (df["volume"] > 0),
                   ["enter_short", "enter_tag"]] = (1, "overbought_spike")
        return df

    def populate_exit_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df.loc[(df["close"] > df["bb_mid"]) & (df["volume"] > 0), ["exit_long", "exit_tag"]] = (1, "back_to_mean")
        df.loc[(df["close"] < df["bb_mid"]) & (df["volume"] > 0), ["exit_short", "exit_tag"]] = (1, "back_to_mean")
        return df


class DipBuyerFutLong(DipBuyerFut):
    """Same rules, longs only (to see what the short side adds)."""

    shorts_enabled = False


class DipBuyerFutSafe(DipBuyerFut):
    """DipBuyerFut + risk management, 1x leverage:
    - each trade risks RISK_PER_TRADE of the wallet (stake = risk / stop distance, never above the config stake)
    - pause the pair after any trade, stop ALL buying after 2 stop-losses in a row-ish window,
      and stop for a day-ish after a 3% wallet drawdown (windows are in candles, so they scale with the timeframe)
    Backtest with --enable-protections or the protections are ignored.
    shortcut: protections are fixed in candles, retune per timeframe once the strategy shows an edge.
    """

    RISK_PER_TRADE = 0.01  # 1% of wallet lost if the stop is hit

    @property
    def protections(self):
        return [
            {"method": "CooldownPeriod", "stop_duration_candles": 2},
            {"method": "StoplossGuard", "lookback_period_candles": 24, "trade_limit": 2,
             "stop_duration_candles": 12, "only_per_pair": False},
            {"method": "MaxDrawdown", "lookback_period_candles": 48, "trade_limit": 3,
             "stop_duration_candles": 24, "max_allowed_drawdown": 0.03,
             "calculation_mode": "equity"},  # default "ratios" adds up per-trade % (one -5% stop = 5% "drawdown"); equity = % of the wallet
        ]

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake, max_stake,
                            leverage, entry_tag, side, **kwargs) -> float:
        risk_stake = self.wallets.get_total_stake_amount() * self.RISK_PER_TRADE / abs(self.stoploss)
        return max(min_stake or 0, min(risk_stake, proposed_stake, max_stake))


class DipBuyerFutNoGuard(DipBuyerFutSafe):
    """Safe without the StoplossGuard and without the per-pair CooldownPeriod: every coin is checked all the time.
    Only the MaxDrawdown pause is left.
    shortcut: a signal stays true for the whole 4h candle, so a coin can be re-entered right after an exit while
    the same signal is still on (that is the point of removing the cooldown); put CooldownPeriod back if it churns.
    """

    @property
    def protections(self):
        return [p for p in super().protections if p["method"] not in ("StoplossGuard", "CooldownPeriod")]
