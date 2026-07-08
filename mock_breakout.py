import asyncio
from redis import asyncio as aioredis

# ── Config ────────────────────────────────────────────────────────────────────
REDIS_URL = "redis://localhost:6379"
TOKEN     = "408065"   # INFY

# All timestamps are UTC. IST = UTC + 05:30, so:
#   09:13 IST = 03:43 UTC  (baseline bars)
#   09:15 IST = 03:45 UTC  (ORB window opens)
#   09:30 IST = 04:00 UTC  (ORB window closes — levels freeze)
#   09:31 IST = 04:01 UTC  (first post-ORB bar — breakout detected here)


async def flush(redis, ltp, volume, timestamp, label=""):
    """Helper: send a single tick and print what it does."""
    await redis.xadd("stream:ticks", {
        "token": TOKEN, "ltp": str(ltp),
        "volume": str(volume), "timestamp": timestamp
    })
    if label:
        print(f"    tick → ltp={ltp} vol={volume}  [{label}]")


async def run():
    redis = await aioredis.from_url(REDIS_URL, decode_responses=True)

    # ── Step 1: Trim leftover data from previous runs ────────────────────────
    print("--- TRIMMING OLD STREAM DATA (safe reset) ---")
    for stream in ("stream:ticks", "stream:bars_complete",
                   "stream:features_ready", "stream:signals"):
        await redis.xtrim(stream, maxlen=0, approximate=False)
    print("    Old stream messages trimmed. Consumer groups preserved.\n")

    # ── Step 2: Seed volume baseline (09:13–09:14 IST) ───────────────────────
    print("--- SEEDING VOLUME BASELINE (pre-ORB, 09:13–09:14 IST) ---")

    await flush(redis, 1495, 3000,  "2026-06-25T03:43:10+00:00", "09:13 bar tick 1")
    await flush(redis, 1497, 5500,  "2026-06-25T03:44:05+00:00", "flush 09:13 → opens 09:14")
    await asyncio.sleep(1.5)

    await flush(redis, 1498, 6000,  "2026-06-25T03:44:30+00:00", "09:14 bar tick 2")
    await flush(redis, 1499, 9000,  "2026-06-25T03:45:05+00:00", "flush 09:14 → opens 09:15")
    await asyncio.sleep(1.5)

    # ── Step 3: ORB window (09:15 IST = 03:45 UTC) ───────────────────────────
    print("\n--- FORMING OPENING RANGE (09:15 IST bar) ---")

    await flush(redis, 1500, 12000, "2026-06-25T03:45:10+00:00", "09:15 bar — sets orb_low=1499")
    await flush(redis, 1505, 20000, "2026-06-25T03:45:45+00:00", "09:15 bar — sets orb_high=1505")
    await flush(redis, 1503, 23000, "2026-06-25T03:46:05+00:00", "flush 09:15 → opens 09:16")
    await asyncio.sleep(1.5)

    # ── Step 4: Filler bars 09:16–09:29 IST (03:46–03:59 UTC) ───────────────
    print("\n--- FILLING 09:16 → 09:29 IST (ORB window still open) ---")

    filler_times = [
        ("2026-06-25T03:47:05+00:00", "flush 09:16"),
        ("2026-06-25T03:48:05+00:00", "flush 09:17"),
        ("2026-06-25T03:49:05+00:00", "flush 09:18"),
        ("2026-06-25T03:50:05+00:00", "flush 09:19"),
        ("2026-06-25T03:51:05+00:00", "flush 09:20"),
        ("2026-06-25T03:52:05+00:00", "flush 09:21"),
        ("2026-06-25T03:53:05+00:00", "flush 09:22"),
        ("2026-06-25T03:54:05+00:00", "flush 09:23"),
        ("2026-06-25T03:55:05+00:00", "flush 09:24"),
        ("2026-06-25T03:56:05+00:00", "flush 09:25"),
        ("2026-06-25T03:57:05+00:00", "flush 09:26"),
        ("2026-06-25T03:58:05+00:00", "flush 09:27"),
        ("2026-06-25T03:59:05+00:00", "flush 09:28"),
        ("2026-06-25T04:00:05+00:00", "flush 09:29 → THIS crosses 09:30 → ORB LOCKS"),
    ]

    vol = 25000
    for ts, label in filler_times:
        vol += 1000
        await flush(redis, 1503, vol, ts, label)
        await asyncio.sleep(1.5)

    await asyncio.sleep(2.0)
    print("    ORB levels now LOCKED: orb_high=1505, orb_low=1499\n")

    # ── Step 5: BREAKOUT bar (09:30 IST = 04:00 UTC) ─────────────────────────
    print("--- TRIGGERING BREAKOUT BAR ---")

    await flush(redis, 1506.5, 80000,  "2026-06-25T04:00:30+00:00", "09:30 bar — price rips above ORB")
    await flush(redis, 1507.0, 110000, "2026-06-25T04:00:50+00:00", "09:30 bar — volume spike confirms")
    await flush(redis, 1506.8, 115000, "2026-06-25T04:01:05+00:00", "flush 09:30 → triggers ML evaluation")

    print("\n--- WAITING FOR PIPELINE (aggregator → features → ml_engine) ---")
    await asyncio.sleep(6.0)

    # ── Step 6: Check output ──────────────────────────────────────────────────
    print("--- CHECKING stream:signals FOR OUTPUT ---")
    results = await redis.xrange("stream:signals", "-", "+")

    if results:
        print(f"\n✅ PIPELINE END-TO-END TEST PASSED — {len(results)} signal(s) published:\n")
        for msg_id, fields in results:
            print(f"  Token     : {fields.get('token')}")
            print(f"  Direction : {fields.get('direction')}")
            print(f"  Entry     : ₹{fields.get('entry_price')}")
            print(f"  Stop Loss : ₹{fields.get('stop_loss')}")
            print(f"  Target    : ₹{fields.get('target')}")
            print(f"  R/R       : 1:{fields.get('risk_reward')}")
            print(f"  Confidence: {float(fields.get('confidence', 0)):.2%}")
            print()
    else:
        print("\n❌ STILL NO SIGNAL — run these to debug:")
        print("  redis-cli XLEN stream:ticks")
        print("  redis-cli XLEN stream:bars_complete")
        print("  redis-cli XLEN stream:features_ready")
        print("  redis-cli XLEN stream:signals")
        print("\n  redis-cli XRANGE stream:features_ready - + COUNT 1")
        print("  (check orb_high, orb_locked, close vs orb_high in the payload)")

    await redis.aclose()


if __name__ == "__main__":
    asyncio.run(run())
