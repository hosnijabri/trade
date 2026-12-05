import json
import time
from pathlib import Path

import talib.abstract as ta
from pandas import DataFrame

from freqtrade.enums import RunMode
from freqtrade.strategy import IStrategy


class DipBuyer(IStrategy):
    """Mean reversion: buy an oversold dip below the lower Bollinger band while the
    long-term trend is up, take a small quick profit, exit early when price recovers.
    Win rate is high by design: small target, wide stop.
    shortcut: long-only spot, fixed % target, tune per timeframe/coin before trusting it.
    """

    INTERFACE_VERSION = 3
    timeframe = "1m"
    can_short = False
    startup_candle_count = 220

    minimal_roi = {"0": 0.006}  # quick profit
    stoploss = -0.02  # wide stop = rare but bigger losses
    use_exit_signal = False

    RSI_BUY = 40

    def populate_indicators(self, df: DataFrame, metadata: dict) -> DataFrame:
        df["rsi"] = ta.RSI(df, timeperiod=14)
        bb = ta.BBANDS(df, timeperiod=20, nbdevup=2.0, nbdevdn=2.0)
        df["bb_lower"], df["bb_mid"] = bb["lowerband"], bb["middleband"]
        df["ema200"] = ta.EMA(df, timeperiod=200)
        return df

    def populate_entry_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df.loc[(df["rsi"] < self.RSI_BUY) & (df["close"] < df["bb_lower"])
               & (df["close"] > df["ema200"]) & (df["volume"] > 0),
               ["enter_long", "enter_tag"]] = (1, "oversold_dip")
        return df

    def populate_exit_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df.loc[(df["close"] > df["bb_mid"]) & (df["volume"] > 0), ["exit_long", "exit_tag"]] = (1, "back_to_mean")
        return df

    def confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force, current_time,
                            entry_tag, side, **kwargs) -> bool:
        # news_watch.py writes this file on risky headlines; skip new buys until block_until.
        # Only live/dry-run: in backtests the file's wall-clock time would wrongly block history.
        if self.dp.runmode not in (RunMode.LIVE, RunMode.DRY_RUN):
            return True
        try:
            sig = json.loads((Path(self.config["user_data_dir"]) / "news_signal.json").read_text())
            return time.time() >= sig.get("block_until", 0)
        except Exception:
            return True




