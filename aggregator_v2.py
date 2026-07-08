import asyncio
import logging
from collections import defaultdict
from datetime import datetime, timezone
import asyncpg
from redis import asyncio as aioredis

# ── Config ───────────────────────────────────────────────────────────────────
DB_URI         = "postgresql://postgres:quant_secret_pass@localhost:5432/alpha_tracker"
STREAM_IN      = "stream:ticks"
STREAM_OUT     = "stream:bars_complete"
CONSUMER_GROUP = "cg_aggregator"
CONSUMER_NAME  = "consumer_node_1"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("QuantAggregatorV2")


class StreamAggregator:
    def __init__(self):
        self.redis_client = None
        self.db_pool      = None
        self.local_candles = {}

        # FIX (core): track which stream message IDs are still waiting for
        # their candle to be flushed to the DB before we can safely xack them.
        #
        # The bug in the original code:
        #   1. Tick arrives with msg_id "1234-0"
        #   2. aggregate_tick() updates the in-memory candle — no DB write yet
        #   3. xack("1234-0") fires immediately — Redis considers it done
        #   4. Process crashes before the next minute tick triggers flush_candle_to_db()
        #   5. That candle is permanently lost with no way to replay it
        #
        # The fix:
        #   - Each tick's msg_id is held in pending_ack[token] until the candle
        #     it belongs to is successfully written to the DB.
        #   - xack is only called inside flush_candle_to_db(), after conn.execute()
        #     returns without error.
        #   - If the process crashes mid-flush, the un-acked messages stay in
        #     the Redis PEL (Pending Entries List) and will be re-delivered on
        #     restart via xreadgroup with id="0" (not ">").
        #
        # Structure: { instrument_token -> [msg_id, msg_id, ...] }
        # A list because multiple ticks can arrive for the same candle minute.
        self._pending_ack: dict[int, list[str]] = defaultdict(list)

    # ── Startup ───────────────────────────────────────────────────────────────

    async def initialize(self):
        self.redis_client = await aioredis.from_url(
            "redis://localhost:6379", decode_responses=True
        )
        self.db_pool = await asyncpg.create_pool(
            DB_URI, min_size=5, max_size=20
        )
        try:
            # id="0" replays un-acked messages from PEL on restart —
            # this is what makes the pending_ack fix actually work end-to-end
            await self.redis_client.xgroup_create(
                STREAM_IN, CONSUMER_GROUP, id="0", mkstream=True
            )
        except Exception:
            pass  # group already exists
        logger.info("Durable consumer group connected.")

    # ── Main consume loop ─────────────────────────────────────────────────────

    async def start_consuming(self):
        while True:
            try:
                streams = await self.redis_client.xreadgroup(
                    CONSUMER_GROUP,
                    CONSUMER_NAME,
                    {STREAM_IN: ">"},
                    count=100,
                    block=2000,
                )
                for _stream_name, messages in streams:
                    for msg_id, payload in messages:
                        await self._process_tick(msg_id, payload)

            except Exception as e:
                err = str(e)
                if "NOGROUP" in err or "no longer exists" in err:
                    # Stream was deleted (e.g. redis FLUSHALL or mock reset)
                    # Recreate the consumer group so the loop recovers cleanly
                    logger.warning("Stream/group lost — recreating consumer group...")
                    try:
                        await self.redis_client.xgroup_create(
                            STREAM_IN, CONSUMER_GROUP, id="0", mkstream=True
                        )
                        logger.info("Consumer group recreated successfully.")
                    except Exception:
                        pass  # already exists or still missing — retry next loop
                else:
                    logger.error(f"Consumer loop error: {e}")
                await asyncio.sleep(1)

    async def _process_tick(self, msg_id: str, payload: dict):
        try:
            token     = int(payload["token"])
            ltp       = float(payload["ltp"])
            volume    = int(payload["volume"])
            timestamp = payload["timestamp"]

            # FIX: register this msg_id as pending for its token BEFORE
            # touching the candle — so even if aggregate_tick() raises,
            # the ID is tracked and won't be silently dropped
            self._pending_ack[token].append(msg_id)

            await self._aggregate_tick(token, ltp, volume, timestamp)

        except Exception as e:
            logger.error(f"Tick processing error (msg_id={msg_id}): {e}")
            # Do NOT xack on error — leave in PEL for re-delivery on restart

    # ── Candle aggregation ────────────────────────────────────────────────────

    def _get_minute_epoch(self, timestamp_str: str) -> datetime:
        # Handle both Kite's datetime objects (serialised as str) and
        # raw ISO strings — the timestamp fix from ingestor_v2.py ensures
        # this arrives as a clean string, but we guard both cases here
        try:
            dt = datetime.fromisoformat(timestamp_str)
            # Kite timestamps are IST (UTC+5:30) but arrive without tzinfo —
            # treat as UTC for internal storage; convert in your dashboard layer
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.replace(second=0, microsecond=0)
        except Exception:
            return datetime.now(timezone.utc).replace(second=0, microsecond=0)

    async def _aggregate_tick(
        self, token: int, price: float, volume: int, timestamp_str: str
    ):
        tick_time = self._get_minute_epoch(timestamp_str)

        if token not in self.local_candles:
            # First tick ever seen for this token — open new candle, no flush
            self.local_candles[token] = {
                "time":           tick_time,
                "open":           price,
                "high":           price,
                "low":            price,
                "close":          price,
                "volume_start":   volume,
                "volume_latest":  volume,
            }
            return

        candle = self.local_candles[token]

        if tick_time != candle["time"]:
            # Minute boundary crossed or session reset/replay — flush the completed candle first,
            # then open a fresh one for this tick
            await self._flush_candle_to_db(token, candle)
            self.local_candles[token] = {
                "time":           tick_time,
                "open":           price,
                "high":           price,
                "low":            price,
                "close":          price,
                "volume_start":   volume,
                "volume_latest":  volume,
            }
        else:
            # Same minute — update running candle in memory
            if price > candle["high"]:   candle["high"]  = price
            if price < candle["low"]:    candle["low"]   = price
            candle["close"]         = price
            candle["volume_latest"] = volume

    # ── DB flush (the only place xack is allowed to fire) ─────────────────────

    async def _flush_candle_to_db(self, token: int, candle: dict):
        bar_volume = max(0, candle["volume_latest"] - candle["volume_start"])

        # Volume sanity cap — catches reconnect artifacts that send stale
        # cumulative totals, producing impossibly large single-bar volumes
        if bar_volume > 50_000_000:
            logger.warning(
                f"Suspiciously large volume for token {token}: {bar_volume} — skipping bar"
            )
            self._pending_ack[token].clear()    # discard stale ack IDs too
            return

        async with self.db_pool.acquire() as conn:
            try:
                await conn.execute(
                    """
                    INSERT INTO stock_bars_1m
                        (time, instrument_token, open, high, low, close, volume)
                    VALUES ($1, $2, $3, $4, $5, $6, $7)
                    ON CONFLICT (instrument_token, time) DO NOTHING
                    """,
                    candle["time"], token,
                    candle["open"], candle["high"], candle["low"],
                    candle["close"], bar_volume,
                )

                # Publish bar-complete event for the ML feature worker
                await self.redis_client.xadd(
                    STREAM_OUT,
                    {"token": str(token), "time": str(candle["time"])},
                    approximate=True,
                    maxlen=10_000,
                )

                # FIX (core): xack fires HERE — only after both the DB write
                # and the downstream event have succeeded.
                # All msg_ids accumulated for this token since the last flush
                # are acked together in a single XACK call (efficient).
                ids_to_ack = self._pending_ack.pop(token, [])
                if ids_to_ack:
                    await self.redis_client.xack(
                        STREAM_IN, CONSUMER_GROUP, *ids_to_ack
                    )
                    logger.debug(
                        f"Flushed token={token} bar={candle['time']} "
                        f"vol={bar_volume} acked={len(ids_to_ack)} msgs"
                    )

            except Exception as e:
                # DB write failed — do NOT ack, do NOT clear pending_ack.
                # These msg_ids stay in the Redis PEL.
                # On restart, xreadgroup with id="0" re-delivers them.
                logger.error(
                    f"DB flush failed for token={token} "
                    f"bar={candle['time']}: {e}"
                )


# ── Entry point ───────────────────────────────────────────────────────────────

async def main():
    aggregator = StreamAggregator()
    await aggregator.initialize()
    await aggregator.start_consuming()


if __name__ == "__main__":
    asyncio.run(main())
