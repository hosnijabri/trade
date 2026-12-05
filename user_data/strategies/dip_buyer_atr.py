import json
import time
from pathlib import Path

from pandas import DataFrame

import talib.abstract as ta
from freqtrade.enums import RunMode
from freqtrade.strategy import IStrategy, stoploss_from_absolute


class DipBuyerATR(IStrategy):
    """Long-only dip-buy, the one pattern that survived the research (research/RESEARCH_LOG.md, Entries 9-14):
    RSI14<40 and close below the lower Bollinger(20,2) band while above the EMA200, taken only when volatility is
    high (ATR/close percentile over the last 180 candles >= 0.75). Exits: stop 3 ATR (never wider than 8%),
    target 2 ATR, or close back above the Bollinger middle. Each trade risks 1% of the wallet. 1x, no shorts.
    ATR is the ATR of the signal candle (the last closed candle before the entry).
    shortcut: parameters were picked on one history (>6,000 variants tried), so this is a forward paper test, not a proven edge.
    """

    INTERFACE_VERSION = 3
    timeframe = "4h"
    can_short = False
    startup_candle_count = 400

    minimal_roi = {"0": 100}      # real target comes from custom_roi (2 ATR); this only has to exist
    use_custom_roi = True
    stoploss = -0.08              # hard cap; custom_stoploss tightens it to 3 ATR when that is closer
    use_custom_stoploss = True
    use_exit_signal = True

    RSI_BUY = 40
    VOL_Q = 0.75
    VOL_W = 180
    SL_ATR = 3.0
    TP_ATR = 2.0
    STOP_CAP = 0.08
    RISK_PER_TRADE = 0.01
    ROUND_TRIP_FEE = 0.001

    def leverage(self, pair, current_time, current_rate, proposed_leverage, max_leverage, entry_tag, side, **kwargs):
        return 1.0

    @property
    def protections(self):
        return [{"method": "CooldownPeriod", "stop_duration_candles": 2}]

    def confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force, current_time,
                            entry_tag, side, **kwargs) -> bool:
        # same news pause as dip_buyer_fut.py (shortcut: copied, not imported, so each strategy file stands alone)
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
        df["bb_lower"], df["bb_mid"] = bb["lowerband"], bb["middleband"]
        df["ema200"] = ta.EMA(df, timeperiod=200)
        df["atr"] = ta.ATR(df, timeperiod=14)
        df["atr_pct"] = (df["atr"] / df["close"]).rolling(self.VOL_W).rank(pct=True)
        return df

    def populate_entry_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        sig = ((df["rsi"] < self.RSI_BUY) & (df["close"] < df["bb_lower"]) & (df["close"] > df["ema200"])
               & (df["atr_pct"] >= self.VOL_Q) & (df["volume"] > 0))
        df.loc[sig & ~sig.shift(1, fill_value=False), ["enter_long", "enter_tag"]] = (1, "vol_dip")
        return df

    def populate_exit_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df.loc[(df["close"] > df["bb_mid"]) & (df["volume"] > 0), ["exit_long", "exit_tag"]] = (1, "back_to_mean")
        return df

    def _signal_atr(self, pair, open_date):
        """ATR of the last candle that was already closed when the trade opened (the signal candle)."""
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        done = df[df["date"] + self._tf_delta <= open_date]
        return float(done["atr"].iloc[-1]) if len(done) else None

    @property
    def _tf_delta(self):
        from pandas import Timedelta
        return Timedelta(hours=4)

    def custom_stoploss(self, pair, trade, current_time, current_rate, current_profit, after_fill=False, **kwargs):
        atr = self._signal_atr(pair, trade.open_date_utc)
        if not atr:
            return None
        dist = min(self.SL_ATR * atr / trade.open_rate, self.STOP_CAP)
        return stoploss_from_absolute(trade.open_rate * (1 - dist), current_rate, is_short=False, leverage=trade.leverage)

    def custom_roi(self, pair, trade, current_time, trade_duration, entry_tag, side, **kwargs):
        atr = self._signal_atr(pair, trade.open_date_utc)
        return (self.TP_ATR * atr / trade.open_rate + self.ROUND_TRIP_FEE) if atr else None

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake, max_stake,
                            leverage, entry_tag, side, **kwargs) -> float:
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        last = df.iloc[-1]
        dist = min(self.SL_ATR * last["atr"] / last["close"], self.STOP_CAP) if last["atr"] == last["atr"] else self.STOP_CAP
        risk_stake = self.wallets.get_total_stake_amount() * self.RISK_PER_TRADE / dist
        return max(min_stake or 0, min(risk_stake, proposed_stake, max_stake))
