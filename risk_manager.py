import asyncio
import logging
from datetime import datetime, timezone, timedelta
from redis import asyncio as aioredis

# ── Config ────────────────────────────────────────────────────────────────────
STREAM_IN      = "stream:signals"
STREAM_OUT     = "stream:approved_orders"
CONSUMER_GROUP = "cg_risk"
CONSUMER_NAME  = "node_1"

# NSE session boundary
IST            = timezone(timedelta(hours=5, minutes=30))
SESSION_OPEN   = (9,  15)
SESSION_CLOSE  = (15, 30)

# ── Capital & risk parameters ─────────────────────────────────────────────────
ACCOUNT_EQUITY      = 500_000.0   # ₹5,00,000 total capital
MAX_TRADE_RISK_PCT  = 0.02        # 2% max risk per individual trade
MAX_DAILY_LOSS_PCT  = 0.05        # 5% daily drawdown → kill-switch triggers
MAX_OPEN_POSITIONS  = 3           # max concurrent live trades at any time
MAX_CAPITAL_DEPLOY  = 0.80        # never deploy more than 80% of capital at once

# Position size guardrails (NSE equities)
MIN_QTY             = 1           # minimum 1 share
MAX_QTY             = 5_000       # hard cap — prevents runaway sizing on tiny SL

# Deduplication window — ignore repeat signals for the same token within N seconds
DEDUP_WINDOW_SECS   = 120         # 2 minutes

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("RiskMgr")


class DailyState:
    """
    Resets at SESSION_OPEN each trading day.
    Tracks all intraday P&L and open position exposure.
    """
    def __init__(self):
        self.session_date     = None

        # P&L tracking
        self.realised_pnl     = 0.0     # closed trade P&L this session
        self.total_risk_taken = 0.0     # sum of risk_amount across approved trades

        # Open position registry: { token -> { entry, stop, qty, risk } }
        self.open_positions: dict[str, dict] = {}

        # Capital deployed in open trades (entry × qty)
        self.deployed_capital = 0.0

        # Deduplication: { token -> last_approved_timestamp (UTC) }
        self.last_signal_time: dict[str, datetime] = {}

        # Kill-switch state
        self.kill_switch_active = False


class RiskManager:
    def __init__(self):
        self.redis_client = None
        self.state        = DailyState()

    async def initialize(self):
        self.redis_client = await aioredis.from_url(
            "redis://localhost:6379", decode_responses=True
        )
        try:
            await self.redis_client.xgroup_create(
                STREAM_IN, CONSUMER_GROUP, id="0", mkstream=True
            )
        except Exception:
            pass
        logger.info(
            f"Risk Manager online — Capital ₹{ACCOUNT_EQUITY:,.0f} | "
            f"Max risk/trade {MAX_TRADE_RISK_PCT:.0%} | "
            f"Kill-switch at {MAX_DAILY_LOSS_PCT:.0%} drawdown"
        )

    # ── Consume loop ──────────────────────────────────────────────────────────

    async def start_consuming(self):
        while True:
            try:
                streams = await self.redis_client.xreadgroup(
                    CONSUMER_GROUP, CONSUMER_NAME,
                    {STREAM_IN: ">"},
                    count=10, block=2000,
                )
                if not streams:
                    continue

                for _stream_name, messages in streams:
                    for msg_id, payload in messages:
                        await self._process_signal(msg_id, payload)

            except Exception as e:
                err = str(e)
                if "NOGROUP" in err or "no longer exists" in err:
                    logger.warning("Stream/group lost — recreating consumer group...")
                    try:
                        await self.redis_client.xgroup_create(
                            STREAM_IN, CONSUMER_GROUP, id="0", mkstream=True
                        )
                        logger.info("Consumer group recreated.")
                    except Exception:
                        pass
                else:
                    logger.error(f"Consumer loop error: {e}")
                await asyncio.sleep(1)

    # ── Signal processing ─────────────────────────────────────────────────────

    async def _process_signal(self, msg_id: str, payload: dict):
        try:
            token       = payload["token"]
            direction   = payload["direction"]
            entry_price = float(payload["entry_price"])
            stop_loss   = float(payload["stop_loss"])
            target      = float(payload["target"])
            confidence  = float(payload["confidence"])
            risk_reward = float(payload.get("risk_reward", 0))
            timestamp   = payload.get("timestamp", "")

            now_utc = datetime.now(timezone.utc)
            now_ist = now_utc.astimezone(IST)

            # ── Session reset check ───────────────────────────────────────────
            self._maybe_reset_session(now_ist)

            # ── Gate 1: Session boundary ──────────────────────────────────────
            bar_hm = (now_ist.hour, now_ist.minute)
            if bar_hm < SESSION_OPEN or bar_hm >= SESSION_CLOSE:
                logger.info(f"Signal for {token} outside NSE session hours — discarded.")
                await self.redis_client.xack(STREAM_IN, CONSUMER_GROUP, msg_id)
                return

            # ── Gate 2: Kill-switch ───────────────────────────────────────────
            if self.state.kill_switch_active:
                logger.warning(
                    f"KILL-SWITCH ACTIVE — daily loss limit reached. "
                    f"Signal for {token} rejected. No new trades until tomorrow."
                )
                await self.redis_client.xack(STREAM_IN, CONSUMER_GROUP, msg_id)
                return

            # ── Gate 3: Deduplication ─────────────────────────────────────────
            last_time = self.state.last_signal_time.get(token)
            if last_time is not None:
                elapsed = (now_utc - last_time).total_seconds()
                if elapsed < DEDUP_WINDOW_SECS:
                    logger.info(
                        f"Duplicate signal for {token} within {elapsed:.0f}s "
                        f"(window={DEDUP_WINDOW_SECS}s) — skipped."
                    )
                    await self.redis_client.xack(STREAM_IN, CONSUMER_GROUP, msg_id)
                    return

            # ── Gate 4: Already in this position ─────────────────────────────
            if token in self.state.open_positions:
                logger.info(
                    f"Already holding {token} — signal ignored until position closes."
                )
                await self.redis_client.xack(STREAM_IN, CONSUMER_GROUP, msg_id)
                return

            # ── Gate 5: Max concurrent positions ─────────────────────────────
            if len(self.state.open_positions) >= MAX_OPEN_POSITIONS:
                logger.warning(
                    f"Max open positions ({MAX_OPEN_POSITIONS}) reached — "
                    f"signal for {token} queued out."
                )
                await self.redis_client.xack(STREAM_IN, CONSUMER_GROUP, msg_id)
                return

            # ── Gate 6: SL distance validity ─────────────────────────────────
            sl_dist = abs(entry_price - stop_loss)
            if sl_dist <= 0:
                logger.warning(f"Invalid SL distance ({sl_dist}) for {token} — skipped.")
                await self.redis_client.xack(STREAM_IN, CONSUMER_GROUP, msg_id)
                return

            # ── Position sizing ───────────────────────────────────────────────
            # Risk amount = 2% of total equity (not deployed capital)
            # This keeps risk consistent regardless of how much is deployed
            risk_amount   = ACCOUNT_EQUITY * MAX_TRADE_RISK_PCT
            raw_qty       = risk_amount / sl_dist
            position_qty  = max(MIN_QTY, min(int(raw_qty), MAX_QTY))
            trade_value   = entry_price * position_qty
            actual_risk   = sl_dist * position_qty

            # ── Gate 7: Capital deployment cap ───────────────────────────────
            if (self.state.deployed_capital + trade_value) > (ACCOUNT_EQUITY * MAX_CAPITAL_DEPLOY):
                logger.warning(
                    f"Capital deployment cap ({MAX_CAPITAL_DEPLOY:.0%}) would be breached "
                    f"by {token} trade (₹{trade_value:,.0f}) — rejected."
                )
                await self.redis_client.xack(STREAM_IN, CONSUMER_GROUP, msg_id)
                return

            # ── Gate 8: Daily loss check (pre-trade) ─────────────────────────
            # If this trade stops out, would it breach the daily limit?
            projected_loss = self.state.realised_pnl - actual_risk
            if projected_loss < -(ACCOUNT_EQUITY * MAX_DAILY_LOSS_PCT):
                logger.warning(
                    f"Approving {token} would breach daily loss limit "
                    f"(projected P&L: ₹{projected_loss:,.0f}) — rejected."
                )
                await self.redis_client.xack(STREAM_IN, CONSUMER_GROUP, msg_id)
                return

            # ── All gates passed — approve the order ──────────────────────────
            self.state.open_positions[token] = {
                "entry":          entry_price,
                "stop":           stop_loss,
                "target":         target,
                "qty":            position_qty,
                "risk":           actual_risk,
                "trade_value":    trade_value,
                "approved_at":    now_utc.isoformat(),
            }
            self.state.deployed_capital     += trade_value
            self.state.total_risk_taken     += actual_risk
            self.state.last_signal_time[token] = now_utc

            # ── Publish approved order ────────────────────────────────────────
            order_event = {
                "token":          token,
                "direction":      direction,
                "qty":            str(position_qty),
                "entry_price":    str(entry_price),
                "stop_loss":      str(stop_loss),
                "target":         str(target),
                "trade_value":    str(round(trade_value, 2)),
                "risk_amount":    str(round(actual_risk, 2)),
                "confidence":     str(confidence),
                "risk_reward":    str(risk_reward),
                "timestamp":      timestamp,
                "approved_at":    now_utc.isoformat(),
            }
            await self.redis_client.xadd(
                STREAM_OUT, order_event, approximate=True, maxlen=1_000
            )

            self._log_approval(
                token, direction, position_qty,
                entry_price, stop_loss, target,
                trade_value, actual_risk, confidence, risk_reward
            )

            # xack only after successful publish
            await self.redis_client.xack(STREAM_IN, CONSUMER_GROUP, msg_id)

        except Exception as e:
            logger.error(f"Failed to process signal msg_id={msg_id}: {e}")
            # Leave in PEL — do not xack on error

    # ── Session reset ─────────────────────────────────────────────────────────

    def _maybe_reset_session(self, now_ist: datetime):
        today = now_ist.strftime("%Y-%m-%d")
        if self.state.session_date == today:
            return

        if self.state.session_date is not None:
            logger.info(
                f"New session {today} — resetting daily state. "
                f"Yesterday P&L: ₹{self.state.realised_pnl:+,.2f}"
            )

        self.state = DailyState()
        self.state.session_date = today
        logger.info(f"Daily state initialised for {today}.")

    # ── Public: close a position (call this from your execution bridge) ───────

    def close_position(self, token: str, exit_price: float):
        """
        Call this when your broker confirms a position is closed.
        Updates realised P&L, frees up deployed capital, and checks
        whether the daily kill-switch should now activate.
        """
        pos = self.state.open_positions.pop(token, None)
        if pos is None:
            logger.warning(f"close_position called for {token} but no open position found.")
            return

        pnl = (exit_price - pos["entry"]) * pos["qty"]
        self.state.realised_pnl     += pnl
        self.state.deployed_capital -= pos["trade_value"]

        logger.info(
            f"Position closed: {token} | Exit ₹{exit_price:.2f} | "
            f"P&L ₹{pnl:+,.2f} | Session P&L ₹{self.state.realised_pnl:+,.2f}"
        )

        # ── Kill-switch check ─────────────────────────────────────────────────
        daily_loss_limit = -(ACCOUNT_EQUITY * MAX_DAILY_LOSS_PCT)
        if self.state.realised_pnl <= daily_loss_limit:
            self.state.kill_switch_active = True
            logger.critical(
                f"⛔ KILL-SWITCH TRIGGERED — daily loss ₹{self.state.realised_pnl:,.2f} "
                f"exceeded limit ₹{daily_loss_limit:,.2f}. "
                f"No new trades will be approved until {self.state.session_date} session ends."
            )

    # ── Logging ───────────────────────────────────────────────────────────────

    def _log_approval(
        self, token, direction, qty,
        entry, sl, target,
        trade_value, risk_amount, confidence, rr
    ):
        daily_risk_pct = (self.state.total_risk_taken / ACCOUNT_EQUITY) * 100
        open_count     = len(self.state.open_positions)
        deploy_pct     = (self.state.deployed_capital / ACCOUNT_EQUITY) * 100

        logger.info(
            f"\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"  ✅ ORDER APPROVED\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"  Token       : {token}\n"
            f"  Action      : {direction} {qty} shares\n"
            f"  Entry       : ₹{entry:.2f}\n"
            f"  Stop Loss   : ₹{sl:.2f}\n"
            f"  Target      : ₹{target:.2f}\n"
            f"  R/R         : 1:{rr}\n"
            f"  Trade Value : ₹{trade_value:,.2f}\n"
            f"  Risk Amount : ₹{risk_amount:,.2f}\n"
            f"  ML Conf     : {confidence:.2%}\n"
            f"────────────────────────────────────────\n"
            f"  Open Trades : {open_count}/{MAX_OPEN_POSITIONS}\n"
            f"  Deployed    : ₹{self.state.deployed_capital:,.0f} ({deploy_pct:.1f}%)\n"
            f"  Session Risk: ₹{self.state.total_risk_taken:,.0f} ({daily_risk_pct:.1f}% of equity)\n"
            f"  Session P&L : ₹{self.state.realised_pnl:+,.2f}\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        )


# ── Entry point ───────────────────────────────────────────────────────────────

async def main():
    rm = RiskManager()
    await rm.initialize()
    await rm.start_consuming()


if __name__ == "__main__":
    asyncio.run(main())
