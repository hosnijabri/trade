from datetime import datetime, timedelta

import numpy as np
import talib.abstract as ta
from pandas import DataFrame

from freqtrade.exchange import timeframe_to_minutes, timeframe_to_prev_date
from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy, informative, stoploss_from_absolute, stoploss_from_open


class CombinedFut(IStrategy):
    """Binance futures, 1x leverage, one shared risk layer around two entry ideas:
    - silver_bullet_fvg (5m): inside NY windows, liquidity sweep then fair value gap, long or short,
      stop at the FVG pattern edge, take profit 2R, timeout 3h.
    - oversold_dip / overbought_spike (4h): RSI + Bollinger + EMA200 mean reversion, fixed -5% stop, +1.5% target,
      or exit when the 4h close crosses back through the Bollinger middle.
    Risk: each trade risks RISK_PER_TRADE of the wallet (stake = risk / stop distance, capped by the config stake),
    plus cooldown / stop-loss guard / max-drawdown protections (backtest with --enable-protections).
    shortcut: stops/targets fixed per idea, not tuned; TP checked on candle close; limit-entry on FVG retrace not modelled.
    """

    INTERFACE_VERSION = 3
    timeframe = "5m"
    can_short = True
    startup_candle_count = 220

    minimal_roi = {"0": 100}  # exits are handled in custom_exit
    stoploss = -0.10  # backstop only; the real stops come from custom_stoploss
    use_custom_stoploss = True
    use_exit_signal = True  # also switches custom_exit on; there are no exit signals, only custom_exit

    DIP_ENABLED = True
    SILVER_ENABLED = True
    RISK_PER_TRADE = 0.01  # 1% of wallet lost if the stop is hit
    DIP_STOP, DIP_TARGET = 0.05, 0.015
    RR, LIQ_LOOKBACK, SWEEP_WINDOW, MIN_RISK, MAX_HOURS = 2.0, 24, 12, 0.002, 3
    WINDOW_HOURS_NY = (3, 10, 14)

    @property
    def protections(self):  # in minutes so they do not depend on the 5m base timeframe
        return [
            {"method": "CooldownPeriod", "stop_duration": 60},
            {"method": "StoplossGuard", "lookback_period": 1440, "trade_limit": 3, "stop_duration": 720, "only_per_pair": False},
            {"method": "MaxDrawdown", "lookback_period": 4320, "trade_limit": 4, "stop_duration": 1440, "max_allowed_drawdown": 0.04},
        ]

    def leverage(self, pair, current_time, current_rate, proposed_leverage, max_leverage, entry_tag, side, **kwargs):
        return 1.0

    # ---------- 4h mean-reversion idea ----------
    @informative("4h")
    def populate_indicators_4h(self, df: DataFrame, metadata: dict) -> DataFrame:
        df["rsi"] = ta.RSI(df, timeperiod=14)
        bb = ta.BBANDS(df, timeperiod=20, nbdevup=2.0, nbdevdn=2.0)
        df["bb_lower"], df["bb_mid"], df["bb_upper"] = bb["lowerband"], bb["middleband"], bb["upperband"]
        df["ema200"] = ta.EMA(df, timeperiod=200)
        df["dip_long"] = (df["rsi"] < 40) & (df["close"] < df["bb_lower"]) & (df["close"] > df["ema200"]) & (df["volume"] > 0)
        df["dip_short"] = (df["rsi"] > 60) & (df["close"] > df["bb_upper"]) & (df["close"] < df["ema200"]) & (df["volume"] > 0)
        return df

    # ---------- 5m Silver Bullet idea ----------
    def populate_indicators(self, df: DataFrame, metadata: dict) -> DataFrame:
        hour = df["date"].dt.tz_convert("America/New_York").dt.hour
        df["in_window"] = hour.isin(self.WINDOW_HOURS_NY)
        prior_low = df["low"].shift(1).rolling(self.LIQ_LOOKBACK).min()
        prior_high = df["high"].shift(1).rolling(self.LIQ_LOOKBACK).max()
        df["swept_low"] = (df["low"] < prior_low).astype(float).rolling(self.SWEEP_WINDOW).max() > 0
        df["swept_high"] = (df["high"] > prior_high).astype(float).rolling(self.SWEEP_WINDOW).max() > 0
        df["bull_fvg"] = (df["low"] > df["high"].shift(2)) & (df["close"].shift(1) > df["open"].shift(1))
        df["bear_fvg"] = (df["high"] < df["low"].shift(2)) & (df["close"].shift(1) < df["open"].shift(1))
        df["stop_long"] = np.minimum(df["low"].shift(2), df["close"] * (1 - self.MIN_RISK))
        df["stop_short"] = np.maximum(df["high"].shift(2), df["close"] * (1 + self.MIN_RISK))
        return df

    def populate_entry_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        vol = df["volume"] > 0
        new_4h = df["date_4h"] != df["date_4h"].shift(1)  # first 5m candle after a 4h candle closed
        if self.DIP_ENABLED:
            df.loc[df["dip_long_4h"] & new_4h & vol, ["enter_long", "enter_tag"]] = (1, "oversold_dip")
            df.loc[df["dip_short_4h"] & new_4h & vol, ["enter_short", "enter_tag"]] = (1, "overbought_spike")
        if self.SILVER_ENABLED:
            df.loc[df["in_window"] & df["swept_low"] & df["bull_fvg"] & vol, ["enter_long", "enter_tag"]] = (1, "silver_bullet_fvg")
            df.loc[df["in_window"] & df["swept_high"] & df["bear_fvg"] & vol, ["enter_short", "enter_tag"]] = (1, "silver_bullet_fvg")
        return df

    def populate_exit_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        return df

    # ---------- helpers ----------
    def _signal_row(self, pair: str, when: datetime):
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        sig = timeframe_to_prev_date(self.timeframe, when) - timedelta(minutes=timeframe_to_minutes(self.timeframe))
        row = df.loc[df["date"] == sig]
        return None if row.empty else row.iloc[0]

    def _silver_stop(self, pair: str, trade: Trade):
        row = self._signal_row(pair, trade.open_date_utc)
        if row is None:
            return None
        return float(row["stop_short"] if trade.is_short else row["stop_long"])

    # ---------- risk: position size ----------
    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake, max_stake,
                            leverage, entry_tag, side, **kwargs) -> float:
        if entry_tag == "silver_bullet_fvg":
            row = self._signal_row(pair, current_time)
            stop = None if row is None else float(row["stop_short" if side == "short" else "stop_long"])
            dist = max(abs(current_rate - stop) / current_rate, self.MIN_RISK) if stop else self.MIN_RISK
        else:
            dist = self.DIP_STOP
        risk_stake = self.wallets.get_total_stake_amount() * self.RISK_PER_TRADE / dist
        return max(min_stake or 0, min(risk_stake, proposed_stake, max_stake))

    # ---------- risk: stop loss ----------
    def custom_stoploss(self, pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs):
        if trade.enter_tag == "silver_bullet_fvg":
            stop = self._silver_stop(pair, trade)
            if stop is not None:
                return stoploss_from_absolute(stop, current_rate, is_short=trade.is_short, leverage=trade.leverage)
        return stoploss_from_open(-self.DIP_STOP, current_profit, is_short=trade.is_short, leverage=trade.leverage)

    # ---------- exits ----------
    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        if trade.enter_tag == "silver_bullet_fvg":
            stop = self._silver_stop(pair, trade)
            if stop is not None:
                risk = abs(trade.open_rate - stop)
                hit = current_rate <= trade.open_rate - self.RR * risk if trade.is_short else current_rate >= trade.open_rate + self.RR * risk
                if hit:
                    return "take_profit_2R"
            if current_time - trade.open_date_utc > timedelta(hours=self.MAX_HOURS):
                return "timeout"
            return None
        if current_profit >= self.DIP_TARGET:
            return "roi"
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if len(df):
            last = df.iloc[-1]
            if (last["close_4h"] < last["bb_mid_4h"]) if trade.is_short else (last["close_4h"] > last["bb_mid_4h"]):
                return "back_to_mean"
        return None


class SilverFutOnly(CombinedFut):
    DIP_ENABLED = False


class DipFutOnly(CombinedFut):
    SILVER_ENABLED = False
