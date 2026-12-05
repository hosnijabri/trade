from datetime import datetime, timedelta

import numpy as np
from pandas import DataFrame

from freqtrade.exchange import timeframe_to_minutes, timeframe_to_prev_date
from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy, stoploss_from_absolute


class SilverBullet(IStrategy):
    """ICT-style Silver Bullet, long-only (spot).

    Inside a New York time window (03:00, 10:00, 14:00 hour): price sweeps recent lows
    (sell-side liquidity), then a bullish fair value gap (FVG) forms -> buy.
    Stop = bottom of the FVG pattern, take profit = RR x risk.
    shortcut: long-only and enters at market (not on FVG retrace), add shorting + limit entries on futures.
    shortcut: take profit is checked on candle close, not intrabar.
    """

    INTERFACE_VERSION = 3
    timeframe = "5m"
    can_short = False
    startup_candle_count = 60

    minimal_roi = {"0": 100}
    stoploss = -0.10  # backstop only; the real stop is custom_stoploss
    use_custom_stoploss = True
    use_exit_signal = True

    RR = 2.0  # take profit = RR x risk
    LIQ_LOOKBACK = 24  # candles that define "recent lows" (2h on 5m)
    SWEEP_WINDOW = 12  # sweep must have happened within this many candles
    MIN_RISK = 0.002  # minimum stop distance, 0.2%
    MAX_HOURS = 3  # close a trade that has not resolved by then
    WINDOW_HOURS_NY = (3, 10, 14)

    def populate_indicators(self, df: DataFrame, metadata: dict) -> DataFrame:
        hour = df["date"].dt.tz_convert("America/New_York").dt.hour
        df["in_window"] = hour.isin(self.WINDOW_HOURS_NY)

        prior_low = df["low"].shift(1).rolling(self.LIQ_LOOKBACK).min()
        swept = (df["low"] < prior_low).astype(float)
        df["swept"] = swept.rolling(self.SWEEP_WINDOW).max() > 0

        # bullish FVG: this candle's low is above the high of two candles ago, middle candle is green
        df["bull_fvg"] = (df["low"] > df["high"].shift(2)) & (df["close"].shift(1) > df["open"].shift(1))
        df["stop_level"] = np.minimum(df["low"].shift(2), df["close"] * (1 - self.MIN_RISK))
        return df

    def populate_entry_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df.loc[df["in_window"] & df["swept"] & df["bull_fvg"] & (df["volume"] > 0),
               ["enter_long", "enter_tag"]] = (1, "silver_bullet_fvg")
        return df

    def populate_exit_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        return df

    def _stop_level(self, pair: str, trade: Trade):
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        # the entry fills on the candle after the signal, so the signal is one candle back
        sig = timeframe_to_prev_date(self.timeframe, trade.open_date_utc) - timedelta(
            minutes=timeframe_to_minutes(self.timeframe))
        row = df.loc[df["date"] == sig]
        return None if row.empty else float(row.iloc[0]["stop_level"])

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime, current_rate: float,
                        current_profit: float, after_fill: bool, **kwargs):
        stop = self._stop_level(pair, trade)
        if stop is None:
            return None
        return stoploss_from_absolute(stop, current_rate, is_short=False, leverage=trade.leverage)

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime, current_rate: float,
                    current_profit: float, **kwargs):
        stop = self._stop_level(pair, trade)
        if stop is not None and current_rate >= trade.open_rate + self.RR * (trade.open_rate - stop):
            return "take_profit_2R"
        if current_time - trade.open_date_utc > timedelta(hours=self.MAX_HOURS):
            return "timeout"
        return None
