import asyncio
import json
import logging
import sys
from datetime import datetime, timezone, timedelta
from aiohttp import web
from redis import asyncio as aioredis

PORT   = 8080
DB_URI = "postgresql://postgres:quant_secret_pass@localhost:5432/alpha_tracker"

NAMES = {
    341249: 'HDFCBANK',
    1270529: 'ICICIBANK',
    1510401: 'AXISBANK',
    81153: 'BAJFINANCE',
    492033: 'KOTAKBANK',
    779521: 'SBIN',
    408065: 'INFY',
    2953217: 'TCS',
    969473: 'WIPRO',
    1850625: 'HCLTECH',
    3465729: 'TECHM',
    738561: 'RELIANCE',
    633601: 'ONGC',
    3834113: 'POWERGRID',
    2977281: 'NTPC',
    2815745: 'MARUTI',
    519937: 'M&M',
    4267265: 'BAJAJ-AUTO',
    356865: 'HINDUNILVR',
    424961: 'ITC',
    857857: 'SUNPHARMA',
    225537: 'DRREDDY',
    895745: 'TATASTEEL',
    3001089: 'JSWSTEEL',
    2952193: 'ULTRACEMCO',
    884737: 'TATAMOTORS'
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("DashboardServer")

# ── Helper ────────────────────────────────────────────────────────────────────

def win_rate(total, wins):
    return round(wins / total * 100, 1) if total > 0 else 0

def row_to_signal(r):
    return {
        "time":       str(r["signal_time"]),
        "token":      r["instrument_token"],
        "name":       NAMES.get(r["instrument_token"], str(r["instrument_token"])),
        "direction":  r["direction"],
        "entry":      float(r["entry_price"]),
        "stop":       float(r["stop_loss"]),
        "target":     float(r["target"]),
        "outcome":    r["outcome"],
        "exit":       float(r["exit_price"])  if r["exit_price"]  else None,
        "pnl_pct":    float(r["pnl_pct"])     if r["pnl_pct"]     else None,
        "confidence": float(r["confidence"]),
        "rr":         float(r["risk_reward"])  if r["risk_reward"] else None,
        "model":      r.get("model_version", "mock_v1"),
    }

# ── API: /api/metrics (live Redis metrics) ────────────────────────────────────

async def handle_metrics(request):
    try:
        redis = request.app["redis"]
        data  = await redis.get("accuracy:metrics")
        if data:
            return web.Response(text=data, content_type="application/json")
        return web.Response(
            text=json.dumps({"error": "No metrics yet — accuracy_tracker.py may not be running"}),
            content_type="application/json"
        )
    except Exception as e:
        return web.Response(text=json.dumps({"error": str(e)}),
                            content_type="application/json", status=500)

# ── API: /api/history (full DB history) ──────────────────────────────────────

async def handle_history_api(request):
    try:
        import asyncpg
        pool = await asyncpg.create_pool(DB_URI, min_size=1, max_size=3)
        async with pool.acquire() as conn:
            rows = await conn.fetch("""
                SELECT signal_time, instrument_token, direction,
                       entry_price, stop_loss, target, outcome,
                       exit_price, pnl_pct, confidence, risk_reward, model_version
                FROM signal_outcomes ORDER BY signal_time DESC LIMIT 500
            """)
            stats = await conn.fetchrow("""
                SELECT COUNT(*) as total,
                       COUNT(*) FILTER (WHERE outcome='WIN')     as wins,
                       COUNT(*) FILTER (WHERE outcome='LOSS')    as losses,
                       COUNT(*) FILTER (WHERE outcome='PENDING') as pending,
                       ROUND(AVG(pnl_pct) FILTER (WHERE outcome IN ('WIN','LOSS')),3) as avg_pnl,
                       ROUND(SUM(pnl_rs)  FILTER (WHERE outcome IN ('WIN','LOSS')),2) as total_pnl,
                       MIN(signal_time) as first_signal,
                       MAX(signal_time) as last_signal
                FROM signal_outcomes
            """)
        await pool.close()
        total = int(stats["total"] or 0)
        wins  = int(stats["wins"]  or 0)
        data  = {
            "summary": {
                "total": total, "wins": wins,
                "losses":  int(stats["losses"]  or 0),
                "pending": int(stats["pending"] or 0),
                "win_rate":   win_rate(total, wins),
                "avg_pnl":    float(stats["avg_pnl"]   or 0),
                "total_pnl":  float(stats["total_pnl"] or 0),
                "first_signal": str(stats["first_signal"]) if stats["first_signal"] else None,
                "last_signal":  str(stats["last_signal"])  if stats["last_signal"]  else None,
            },
            "signals": [row_to_signal(r) for r in rows]
        }
        return web.Response(text=json.dumps(data, default=str), content_type="application/json")
    except Exception as e:
        return web.Response(text=json.dumps({"error": str(e)}),
                            content_type="application/json", status=500)

# ── API: /api/hourly (hourly breakdown) ───────────────────────────────────────

async def handle_hourly_api(request):
    """Returns hourly performance breakdown for a given date (default today IST)."""
    try:
        import asyncpg
        IST  = timezone(timedelta(hours=5, minutes=30))
        date_param = request.query.get("date", datetime.now(IST).strftime("%Y-%m-%d"))
        target_date = datetime.strptime(date_param, "%Y-%m-%d").date()

        pool = await asyncpg.create_pool(DB_URI, min_size=1, max_size=3)
        async with pool.acquire() as conn:
            # Hourly stats
            hourly_rows = await conn.fetch("""
                SELECT
                    date_part('hour',
                        signal_time AT TIME ZONE 'Asia/Kolkata') AS hour,
                    COUNT(*) FILTER (WHERE outcome != 'PENDING') AS total,
                    COUNT(*) FILTER (WHERE outcome = 'WIN')      AS wins,
                    COUNT(*) FILTER (WHERE outcome = 'LOSS')     AS losses,
                    COUNT(*) FILTER (WHERE outcome = 'PENDING')  AS pending,
                    ROUND(AVG(pnl_pct) FILTER (WHERE outcome IN ('WIN','LOSS')),3) AS avg_pnl,
                    ROUND(SUM(pnl_rs)  FILTER (WHERE outcome IN ('WIN','LOSS')),2) AS total_pnl
                FROM signal_outcomes
                WHERE DATE(signal_time AT TIME ZONE 'Asia/Kolkata') = $1::date
                GROUP BY hour
                ORDER BY hour
            """, target_date)

            # Per-stock stats for that day
            stock_rows = await conn.fetch("""
                SELECT
                    instrument_token,
                    COUNT(*) FILTER (WHERE outcome != 'PENDING') AS total,
                    COUNT(*) FILTER (WHERE outcome = 'WIN')      AS wins,
                    COUNT(*) FILTER (WHERE outcome = 'LOSS')     AS losses,
                    ROUND(AVG(pnl_pct) FILTER (WHERE outcome IN ('WIN','LOSS')),3) AS avg_pnl
                FROM signal_outcomes
                WHERE DATE(signal_time AT TIME ZONE 'Asia/Kolkata') = $1::date
                GROUP BY instrument_token
                ORDER BY wins DESC
            """, target_date)

            # All signals for that day
            signal_rows = await conn.fetch("""
                SELECT signal_time, instrument_token, direction,
                       entry_price, stop_loss, target, outcome,
                       exit_price, pnl_pct, confidence, risk_reward, model_version
                FROM signal_outcomes
                WHERE DATE(signal_time AT TIME ZONE 'Asia/Kolkata') = $1::date
                ORDER BY signal_time DESC
            """, target_date)

        await pool.close()

        # NSE session hours: 9-10, 10-11, 11-12, 12-13, 13-14, 14-15, 15-16
        hour_labels = {
            9:  "09:15–10:00", 10: "10:00–11:00", 11: "11:00–12:00",
            12: "12:00–13:00", 13: "13:00–14:00", 14: "14:00–15:00",
            15: "15:00–15:30",
        }
        hourly = []
        for r in hourly_rows:
            h   = int(r["hour"])
            tot = int(r["total"] or 0)
            w   = int(r["wins"]  or 0)
            hourly.append({
                "hour":      h,
                "label":     hour_labels.get(h, f"{h}:00"),
                "total":     tot,
                "wins":      w,
                "losses":    int(r["losses"]  or 0),
                "pending":   int(r["pending"] or 0),
                "win_rate":  win_rate(tot, w),
                "avg_pnl":   float(r["avg_pnl"]   or 0),
                "total_pnl": float(r["total_pnl"] or 0),
            })

        stocks = [{
            "token":    r["instrument_token"],
            "name":     NAMES.get(r["instrument_token"], str(r["instrument_token"])),
            "total":    int(r["total"] or 0),
            "wins":     int(r["wins"]  or 0),
            "losses":   int(r["losses"] or 0),
            "win_rate": win_rate(int(r["total"] or 0), int(r["wins"] or 0)),
            "avg_pnl":  float(r["avg_pnl"] or 0),
        } for r in stock_rows]

        return web.Response(text=json.dumps({
            "date":    date_param,
            "hourly":  hourly,
            "stocks":  stocks,
            "signals": [row_to_signal(r) for r in signal_rows],
        }, default=str), content_type="application/json")

    except Exception as e:
        return web.Response(text=json.dumps({"error": str(e)}),
                            content_type="application/json", status=500)

# ── Main dashboard HTML ───────────────────────────────────────────────────────

MAIN_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Alpha Tracker — Dashboard</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
:root{--bg:#08090d;--surface:#0f1117;--border:#1e2130;--saffron:#FF9933;--green:#22c55e;--red:#ef4444;--accent:#00d4ff;--purple:#7c3aed;--gold:#f5c518;--text:#e2e8f0;--muted:#64748b;}
*{margin:0;padding:0;box-sizing:border-box;}
body{background:var(--bg);color:var(--text);font-family:'Space Grotesk',sans-serif;padding:20px;}
h1{text-align:center;font-size:26px;font-weight:700;background:linear-gradient(135deg,var(--saffron),var(--accent));-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;margin-bottom:4px;}
.sub{text-align:center;color:var(--muted);font-size:12px;font-family:'JetBrains Mono',monospace;margin-bottom:20px;}
.live{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--green);margin-right:5px;animation:pulse 2s infinite;}
@keyframes pulse{0%,100%{opacity:1;}50%{opacity:.3;}}
.nav{display:flex;justify-content:center;gap:12px;margin-bottom:20px;}
.nav a{color:var(--muted);text-decoration:none;font-size:13px;padding:6px 16px;border:1px solid var(--border);border-radius:6px;}
.nav a:hover,.nav a.active{color:var(--accent);border-color:var(--accent);}
.alert{background:rgba(239,68,68,.1);border:1px solid rgba(239,68,68,.3);border-radius:8px;padding:10px 16px;margin-bottom:16px;font-size:13px;color:var(--red);display:none;}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-bottom:20px;}
@media(max-width:680px){.grid3{grid-template-columns:1fr;}}
.card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:18px;}
.card.saffron{border-left:3px solid var(--saffron);}
.card.accent{border-left:3px solid var(--accent);}
.card.purple{border-left:3px solid var(--purple);}
.card-label{font-size:11px;font-family:'JetBrains Mono',monospace;color:var(--muted);letter-spacing:1px;margin-bottom:12px;}
.wr{font-size:38px;font-weight:700;text-align:center;margin:6px 0;}
.wr.good{color:var(--green);}.wr.ok{color:var(--gold);}.wr.bad{color:var(--red);}
.meter{height:5px;background:var(--border);border-radius:3px;overflow:hidden;margin:6px 0 14px;}
.mfill{height:100%;border-radius:3px;background:linear-gradient(90deg,var(--purple),var(--accent));transition:width .5s;}
.row{display:flex;justify-content:space-between;font-size:13px;margin-bottom:8px;}
.lbl{color:var(--muted);}
.val{font-family:'JetBrains Mono',monospace;font-weight:500;}
/* Hourly table */
.section-title{font-size:13px;font-weight:600;margin:20px 0 10px;display:flex;align-items:center;gap:8px;}
.section-title::after{content:'';flex:1;height:1px;background:var(--border);}
.htable{width:100%;border-collapse:collapse;font-size:13px;background:var(--surface);border:1px solid var(--border);border-radius:12px;overflow:hidden;margin-bottom:20px;}
.htable th{padding:10px 14px;font-size:11px;font-family:'JetBrains Mono',monospace;color:var(--muted);text-align:left;border-bottom:1px solid var(--border);background:rgba(255,255,255,.02);}
.htable td{padding:9px 14px;border-bottom:1px solid rgba(30,33,48,.5);}
.htable tr:last-child td{border-bottom:none;}
.htable tr:hover td{background:rgba(255,255,255,.02);}
.badge{display:inline-block;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:500;}
.WIN{background:rgba(34,197,94,.15);color:var(--green);}
.LOSS{background:rgba(239,68,68,.15);color:var(--red);}
.PENDING{background:rgba(245,197,24,.15);color:var(--gold);}
.EXPIRED{background:rgba(100,116,139,.15);color:var(--muted);}
.pnl-pos{color:var(--green);}.pnl-neg{color:var(--red);}
.updated{text-align:center;font-size:11px;font-family:'JetBrains Mono',monospace;color:var(--muted);margin-top:12px;}
.date-pick{background:var(--surface);border:1px solid var(--border);border-radius:6px;padding:6px 12px;color:var(--text);font-size:13px;font-family:'Space Grotesk',sans-serif;}
.date-pick:focus{outline:none;border-color:var(--accent);}
</style>
</head>
<body>
<h1>⚡ Alpha Tracker — Accuracy Dashboard</h1>
<p class="sub"><span class="live"></span>NSE VWAP-ORB Strategy · Auto-refreshes every 30s</p>

<div class="nav">
  <a href="/" class="active">Dashboard</a>
  <a href="/hourly">Hourly Analysis</a>
  <a href="/history">Full History</a>
</div>

<div id="drift-alert" class="alert">⚠ DRIFT ALERT: Win rate below 40% — consider retraining the model.</div>

<div class="grid3">
  <div class="card saffron">
    <div class="card-label">TODAY</div>
    <div class="wr" id="d-wr">—</div>
    <div style="text-align:center;font-size:11px;color:var(--muted);margin-bottom:10px;">Win Rate</div>
    <div class="meter"><div class="mfill" id="d-meter" style="width:0%"></div></div>
    <div class="row"><span class="lbl">Signals</span><span class="val" id="d-total">—</span></div>
    <div class="row"><span class="lbl">Wins / Losses</span><span class="val" id="d-wl">—</span></div>
    <div class="row"><span class="lbl">Pending</span><span class="val" id="d-pending">—</span></div>
    <div class="row"><span class="lbl">Avg P&L</span><span class="val" id="d-pnl">—</span></div>
  </div>
  <div class="card accent">
    <div class="card-label">THIS WEEK</div>
    <div class="wr" id="w-wr">—</div>
    <div style="text-align:center;font-size:11px;color:var(--muted);margin-bottom:10px;">Win Rate</div>
    <div class="meter"><div class="mfill" id="w-meter" style="width:0%"></div></div>
    <div class="row"><span class="lbl">Signals</span><span class="val" id="w-total">—</span></div>
    <div class="row"><span class="lbl">Wins / Losses</span><span class="val" id="w-wl">—</span></div>
    <div class="row"><span class="lbl">Avg P&L</span><span class="val" id="w-pnl">—</span></div>
    <div class="row"><span class="lbl">Total P&L/share</span><span class="val" id="w-tpnl">—</span></div>
  </div>
  <div class="card purple">
    <div class="card-label">THIS MONTH</div>
    <div class="wr" id="m-wr">—</div>
    <div style="text-align:center;font-size:11px;color:var(--muted);margin-bottom:10px;">Win Rate</div>
    <div class="meter"><div class="mfill" id="m-meter" style="width:0%"></div></div>
    <div class="row"><span class="lbl">Signals</span><span class="val" id="m-total">—</span></div>
    <div class="row"><span class="lbl">Wins / Losses</span><span class="val" id="m-wl">—</span></div>
    <div class="row"><span class="lbl">Avg P&L</span><span class="val" id="m-pnl">—</span></div>
    <div class="row"><span class="lbl">Total P&L/share</span><span class="val" id="m-tpnl">—</span></div>
  </div>
</div>

<div class="section-title">Recent Signals</div>
<table class="htable">
  <thead><tr>
    <th>TIME (IST)</th><th>STOCK</th><th>DIR</th><th>ENTRY</th>
    <th>SL</th><th>TARGET</th><th>EXIT</th><th>P&L %</th><th>CONF</th><th>OUTCOME</th>
  </tr></thead>
  <tbody id="sig-body"><tr><td colspan="10" style="text-align:center;color:var(--muted);padding:28px;">Waiting for signals...</td></tr></tbody>
</table>

<div class="updated" id="updated-at">Last updated: —</div>

<script>
function wrClass(v){return v>=50?'good':v>=35?'ok':'bad';}
function fmt(v,d=2){return v!=null?v.toFixed(d):'—';}
function pnlHtml(v){if(v==null)return'—';return`<span class="${v>=0?'pnl-pos':'pnl-neg'}">${v>=0?'+':''}${v.toFixed(2)}%</span>`;}

async function refresh(){
  try{
    const r=await fetch('/api/metrics');
    if(!r.ok)return;
    const m=await r.json();

    function fillCard(prefix,d){
      const wr=d.win_rate||0;
      const el=document.getElementById(prefix+'-wr');
      el.textContent=d.total>0?wr.toFixed(1)+'%':'—';
      el.className='wr '+(d.total>0?wrClass(wr):'');
      document.getElementById(prefix+'-meter').style.width=wr+'%';
      document.getElementById(prefix+'-total').textContent=d.total;
      document.getElementById(prefix+'-wl').textContent=(d.wins||0)+' / '+(d.losses||0);
      if(document.getElementById(prefix+'-pending'))
        document.getElementById(prefix+'-pending').textContent=d.pending||0;
      const pnlEl=document.getElementById(prefix+'-pnl');
      pnlEl.textContent=d.total>0?(d.avg_pnl>=0?'+':'')+fmt(d.avg_pnl)+'%':'—';
      pnlEl.className='val '+(d.avg_pnl>=0?'pnl-pos':'pnl-neg');
      if(document.getElementById(prefix+'-tpnl'))
        document.getElementById(prefix+'-tpnl').textContent=d.total>0?'₹'+fmt(d.total_pnl):'—';
    }
    fillCard('d',m.daily);fillCard('w',m.weekly);fillCard('m',m.monthly);

    document.getElementById('drift-alert').style.display=
      ((m.weekly.total||0)>=10&&(m.weekly.win_rate||0)<40)?'block':'none';

    const sigs=m.recent_signals||[];
    const tbody=document.getElementById('sig-body');
    if(sigs.length===0)return;
    tbody.innerHTML=sigs.map(s=>{
      const ist=new Date(s.time).toLocaleString('en-IN',{timeZone:'Asia/Kolkata',hour12:false,month:'short',day:'2-digit',hour:'2-digit',minute:'2-digit'});
      return`<tr>
        <td style="font-family:'JetBrains Mono',monospace;font-size:12px;">${ist}</td>
        <td style="font-weight:600;color:var(--accent);">${s.name||s.token}</td>
        <td><span style="color:${s.direction==='BUY'?'var(--green)':'var(--red)'};">${s.direction}</span></td>
        <td>₹${fmt(s.entry)}</td>
        <td style="color:var(--red);">₹${fmt(s.stop)}</td>
        <td style="color:var(--green);">₹${fmt(s.target)}</td>
        <td>${s.exit?'₹'+fmt(s.exit):'—'}</td>
        <td>${pnlHtml(s.pnl_pct)}</td>
        <td style="font-family:'JetBrains Mono',monospace;">${fmt(s.confidence*100,1)}%</td>
        <td><span class="badge ${s.outcome}">${s.outcome}</span></td>
      </tr>`;
    }).join('');
    document.getElementById('updated-at').textContent='Last updated: '+(m.updated_at||'');
  }catch(e){console.error(e);}
}
refresh();setInterval(refresh,30000);
</script>
</body></html>"""

# ── Hourly analysis page ──────────────────────────────────────────────────────

HOURLY_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Alpha Tracker — Hourly Analysis</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
:root{--bg:#08090d;--surface:#0f1117;--border:#1e2130;--green:#22c55e;--red:#ef4444;--accent:#00d4ff;--gold:#f5c518;--text:#e2e8f0;--muted:#64748b;--saffron:#FF9933;}
*{margin:0;padding:0;box-sizing:border-box;}
body{background:var(--bg);color:var(--text);font-family:'Space Grotesk',sans-serif;padding:20px;}
h1{text-align:center;font-size:24px;font-weight:700;background:linear-gradient(135deg,var(--saffron),var(--accent));-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;margin-bottom:16px;}
.nav{display:flex;justify-content:center;gap:12px;margin-bottom:20px;}
.nav a{color:var(--muted);text-decoration:none;font-size:13px;padding:6px 16px;border:1px solid var(--border);border-radius:6px;}
.nav a:hover,.nav a.active{color:var(--accent);border-color:var(--accent);}
.controls{display:flex;align-items:center;gap:12px;margin-bottom:20px;flex-wrap:wrap;}
.controls label{color:var(--muted);font-size:13px;}
input[type=date],select{background:var(--surface);border:1px solid var(--border);border-radius:6px;padding:7px 12px;color:var(--text);font-size:13px;}
input[type=date]:focus,select:focus{outline:none;border-color:var(--accent);}
button{background:var(--accent);color:#000;border:none;border-radius:6px;padding:7px 18px;font-size:13px;font-weight:600;cursor:pointer;}
button:hover{opacity:.85;}
/* Hour cards */
.hour-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:12px;margin-bottom:24px;}
.hcard{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:14px;position:relative;}
.hcard.best{border-color:var(--green);}
.hcard.worst{border-color:var(--red);}
.hcard-time{font-size:12px;font-family:'JetBrains Mono',monospace;color:var(--muted);margin-bottom:8px;}
.hcard-wr{font-size:28px;font-weight:700;}
.hcard-wr.good{color:var(--green);}.hcard-wr.ok{color:var(--gold);}.hcard-wr.bad{color:var(--red);}
.hcard-row{display:flex;justify-content:space-between;font-size:12px;margin-top:4px;}
.hcard-lbl{color:var(--muted);}
.hcard-val{font-family:'JetBrains Mono',monospace;}
/* Bar chart */
.bar-wrap{margin-bottom:24px;}
.bar-row{display:flex;align-items:center;gap:10px;margin-bottom:8px;}
.bar-label{width:120px;font-size:12px;font-family:'JetBrains Mono',monospace;color:var(--muted);}
.bar-track{flex:1;height:20px;background:var(--border);border-radius:4px;overflow:hidden;position:relative;}
.bar-fill-w{height:100%;background:var(--green);border-radius:4px;transition:width .4s;}
.bar-fill-l{position:absolute;top:0;height:100%;background:var(--red);border-radius:4px;}
.bar-pct{width:50px;font-size:12px;font-family:'JetBrains Mono',monospace;text-align:right;}
/* Tables */
.section-title{font-size:13px;font-weight:600;margin:20px 0 10px;display:flex;align-items:center;gap:8px;}
.section-title::after{content:'';flex:1;height:1px;background:var(--border);}
table{width:100%;border-collapse:collapse;font-size:13px;background:var(--surface);border:1px solid var(--border);border-radius:10px;overflow:hidden;margin-bottom:20px;}
th{padding:9px 14px;font-size:11px;font-family:'JetBrains Mono',monospace;color:var(--muted);text-align:left;border-bottom:1px solid var(--border);background:rgba(255,255,255,.02);}
td{padding:8px 14px;border-bottom:1px solid rgba(30,33,48,.4);}
tr:last-child td{border-bottom:none;}
tr:hover td{background:rgba(255,255,255,.02);}
.badge{display:inline-block;padding:2px 7px;border-radius:4px;font-size:11px;font-weight:500;}
.WIN{background:rgba(34,197,94,.15);color:var(--green);}
.LOSS{background:rgba(239,68,68,.15);color:var(--red);}
.PENDING{background:rgba(245,197,24,.15);color:var(--gold);}
.g{color:var(--green);}.r{color:var(--red);}
</style>
</head>
<body>
<h1>⚡ Alpha Tracker — Hourly Analysis</h1>
<div class="nav">
  <a href="/">Dashboard</a>
  <a href="/hourly" class="active">Hourly Analysis</a>
  <a href="/history">Full History</a>
</div>

<div class="controls">
  <label>Date:</label>
  <input type="date" id="date-pick">
  <button onclick="load()">Load</button>
  <span id="day-summary" style="color:var(--muted);font-size:13px;"></span>
</div>

<!-- Hour cards -->
<div id="hour-grid" class="hour-grid"></div>

<!-- Win rate bar chart -->
<div class="section-title">Win Rate by Hour</div>
<div id="bar-chart" class="bar-wrap"></div>

<!-- Per-stock breakdown -->
<div class="section-title">Per-Stock Performance</div>
<table id="stock-table">
  <thead><tr><th>STOCK</th><th>SIGNALS</th><th>WINS</th><th>LOSSES</th><th>WIN RATE</th><th>AVG P&L</th></tr></thead>
  <tbody id="stock-body"></tbody>
</table>

<!-- All signals -->
<div class="section-title">All Signals <span id="sig-count" style="color:var(--muted);font-size:12px;font-weight:400;"></span></div>
<table>
  <thead><tr>
    <th>TIME</th><th>STOCK</th><th>HOUR</th><th>ENTRY</th><th>SL</th><th>TARGET</th>
    <th>EXIT</th><th>P&L %</th><th>CONF</th><th>OUTCOME</th>
  </tr></thead>
  <tbody id="sig-body"></tbody>
</table>

<script>
function wrClass(v){return v>=50?'good':v>=35?'ok':'bad';}
function fmt(v,d=2){return v!=null?Number(v).toFixed(d):'—';}
function pnl(v){if(v==null)return'—';return`<span class="${v>=0?'g':'r'}">${v>=0?'+':''}${Number(v).toFixed(2)}%</span>`;}

// Set default date to today IST
const todayIST = new Date().toLocaleDateString('en-CA',{timeZone:'Asia/Kolkata'});
document.getElementById('date-pick').value = todayIST;

async function load(){
  const date = document.getElementById('date-pick').value;
  const r    = await fetch(`/api/hourly?date=${date}`);
  const d    = await r.json();
  if(d.error){alert(d.error);return;}

  const hourly  = d.hourly  || [];
  const stocks  = d.stocks  || [];
  const signals = d.signals || [];

  // Day summary
  const tot = hourly.reduce((s,h)=>s+h.total,0);
  const win = hourly.reduce((s,h)=>s+h.wins, 0);
  const wr  = tot>0?Math.round(win/tot*100):0;
  document.getElementById('day-summary').textContent =
    `${date} · ${tot} signals · ${win} wins · ${wr}% win rate`;

  // Hour cards
  const maxWr = Math.max(...hourly.map(h=>h.win_rate),0);
  const minWr = Math.min(...hourly.map(h=>h.win_rate),100);
  document.getElementById('hour-grid').innerHTML = hourly.map(h=>`
    <div class="hcard ${h.win_rate===maxWr&&h.total>0?'best':h.win_rate===minWr&&h.total>0?'worst':''}">
      <div class="hcard-time">${h.label}</div>
      <div class="hcard-wr ${wrClass(h.win_rate)}">${h.total>0?h.win_rate.toFixed(1)+'%':'—'}</div>
      <div class="hcard-row"><span class="hcard-lbl">Signals</span><span class="hcard-val">${h.total+h.pending}</span></div>
      <div class="hcard-row"><span class="hcard-lbl">W / L</span><span class="hcard-val"><span class="g">${h.wins}</span> / <span class="r">${h.losses}</span></span></div>
      <div class="hcard-row"><span class="hcard-lbl">Avg P&L</span><span class="hcard-val ${h.avg_pnl>=0?'g':'r'}">${h.total>0?(h.avg_pnl>=0?'+':'')+fmt(h.avg_pnl)+'%':'—'}</span></div>
      <div class="hcard-row"><span class="hcard-lbl">Total P&L</span><span class="hcard-val ${h.total_pnl>=0?'g':'r'}">${h.total>0?'₹'+fmt(h.total_pnl):'—'}</span></div>
    </div>`).join('');

  // Bar chart
  document.getElementById('bar-chart').innerHTML = hourly.map(h=>{
    const wPct = h.total>0?(h.wins/h.total*100):0;
    const lPct = h.total>0?(h.losses/h.total*100):0;
    return`<div class="bar-row">
      <div class="bar-label">${h.label}</div>
      <div class="bar-track">
        <div class="bar-fill-w" style="width:${wPct}%"></div>
        <div class="bar-fill-l" style="width:${lPct}%;left:${wPct}%"></div>
      </div>
      <div class="bar-pct ${wrClass(h.win_rate)}">${h.total>0?h.win_rate.toFixed(0)+'%':'—'}</div>
    </div>`;
  }).join('');

  // Stock table
  document.getElementById('stock-body').innerHTML = stocks.map(s=>`<tr>
    <td style="font-weight:600;color:var(--accent);">${s.name}</td>
    <td>${s.total}</td>
    <td class="g">${s.wins}</td>
    <td class="r">${s.losses}</td>
    <td><span style="color:${s.win_rate>=50?'var(--green)':s.win_rate>=35?'var(--gold)':'var(--red)'};font-weight:600;">${s.win_rate.toFixed(1)}%</span></td>
    <td>${pnl(s.avg_pnl)}</td>
  </tr>`).join('');

  // Signals table
  document.getElementById('sig-count').textContent = `(${signals.length} signals)`;
  document.getElementById('sig-body').innerHTML = signals.map(s=>{
    const ist = new Date(s.time).toLocaleString('en-IN',{timeZone:'Asia/Kolkata',hour12:false,hour:'2-digit',minute:'2-digit',second:'2-digit'});
    const h   = new Date(s.time).toLocaleString('en-IN',{timeZone:'Asia/Kolkata',hour12:false,hour:'2-digit'});
    return`<tr>
      <td style="font-family:'JetBrains Mono',monospace;font-size:12px;">${ist}</td>
      <td style="font-weight:600;color:var(--accent);">${s.name||s.token}</td>
      <td style="font-family:'JetBrains Mono',monospace;color:var(--muted);">${h}:xx</td>
      <td>₹${fmt(s.entry)}</td>
      <td class="r">₹${fmt(s.stop)}</td>
      <td class="g">₹${fmt(s.target)}</td>
      <td>${s.exit?'₹'+fmt(s.exit):'—'}</td>
      <td>${pnl(s.pnl_pct)}</td>
      <td style="font-family:'JetBrains Mono',monospace;">${fmt((s.confidence||0)*100,1)}%</td>
      <td><span class="badge ${s.outcome}">${s.outcome}</span></td>
    </tr>`;
  }).join('');
}

load();
</script>
</body></html>"""

# ── History page ──────────────────────────────────────────────────────────────

HISTORY_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Alpha Tracker — Full History</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
:root{--bg:#08090d;--surface:#0f1117;--border:#1e2130;--green:#22c55e;--red:#ef4444;--accent:#00d4ff;--gold:#f5c518;--text:#e2e8f0;--muted:#64748b;--saffron:#FF9933;}
*{margin:0;padding:0;box-sizing:border-box;}
body{background:var(--bg);color:var(--text);font-family:'Space Grotesk',sans-serif;padding:20px;}
h1{text-align:center;font-size:24px;font-weight:700;background:linear-gradient(135deg,var(--saffron),var(--accent));-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;margin-bottom:16px;}
.nav{display:flex;justify-content:center;gap:12px;margin-bottom:20px;}
.nav a{color:var(--muted);text-decoration:none;font-size:13px;padding:6px 16px;border:1px solid var(--border);border-radius:6px;}
.nav a:hover,.nav a.active{color:var(--accent);border-color:var(--accent);}
.summary{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:20px;}
@media(max-width:600px){.summary{grid-template-columns:1fr 1fr;}}
.stat{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:14px;text-align:center;}
.stat-val{font-size:26px;font-weight:700;font-family:'JetBrains Mono',monospace;}
.stat-lab{font-size:11px;color:var(--muted);margin-top:4px;}
.g{color:var(--green);}.r{color:var(--red);}.acc{color:var(--accent);}
.filters{display:flex;gap:10px;margin-bottom:14px;flex-wrap:wrap;}
select,input{background:var(--surface);border:1px solid var(--border);border-radius:6px;padding:6px 11px;color:var(--text);font-size:13px;}
select:focus,input:focus{outline:none;border-color:var(--accent);}
.count{color:var(--muted);font-size:12px;margin-bottom:8px;}
table{width:100%;border-collapse:collapse;font-size:13px;background:var(--surface);border:1px solid var(--border);border-radius:10px;overflow:auto;display:block;}
th{padding:9px 14px;font-size:11px;font-family:'JetBrains Mono',monospace;color:var(--muted);text-align:left;border-bottom:1px solid var(--border);white-space:nowrap;}
td{padding:8px 14px;border-bottom:1px solid rgba(30,33,48,.4);white-space:nowrap;}
tr:last-child td{border-bottom:none;}
tr:hover td{background:rgba(255,255,255,.02);}
.badge{display:inline-block;padding:2px 7px;border-radius:4px;font-size:11px;font-weight:500;}
.WIN{background:rgba(34,197,94,.15);color:var(--green);}
.LOSS{background:rgba(239,68,68,.15);color:var(--red);}
.PENDING{background:rgba(245,197,24,.15);color:var(--gold);}
.EXPIRED{background:rgba(100,116,139,.15);color:var(--muted);}
</style>
</head>
<body>
<h1>⚡ Alpha Tracker — Full History</h1>
<div class="nav">
  <a href="/">Dashboard</a>
  <a href="/hourly">Hourly Analysis</a>
  <a href="/history" class="active">Full History</a>
</div>
<div class="summary">
  <div class="stat"><div class="stat-val acc" id="s-total">—</div><div class="stat-lab">TOTAL SIGNALS</div></div>
  <div class="stat"><div class="stat-val" id="s-wr">—</div><div class="stat-lab">WIN RATE</div></div>
  <div class="stat"><div class="stat-val" id="s-pnl">—</div><div class="stat-lab">AVG P&L / TRADE</div></div>
  <div class="stat"><div class="stat-val" id="s-tpnl">—</div><div class="stat-lab">TOTAL P&L / SHARE</div></div>
</div>
<div class="filters">
  <select id="f-outcome" onchange="applyFilters()"><option value="">All Outcomes</option><option>WIN</option><option>LOSS</option><option>PENDING</option></select>
  <select id="f-stock"   onchange="applyFilters()"><option value="">All Stocks</option></select>
  <input  id="f-date"    type="date" onchange="applyFilters()">
  <select id="f-sort"    onchange="applyFilters()">
    <option value="time_desc">Newest First</option>
    <option value="time_asc">Oldest First</option>
    <option value="pnl_desc">Best P&L First</option>
    <option value="pnl_asc">Worst P&L First</option>
    <option value="conf_desc">Highest Confidence</option>
  </select>
</div>
<div class="count" id="row-count"></div>
<table><thead><tr>
  <th>DATE/TIME</th><th>STOCK</th><th>DIR</th><th>ENTRY</th><th>SL</th>
  <th>TARGET</th><th>EXIT</th><th>P&L %</th><th>CONF</th><th>R/R</th><th>OUTCOME</th>
</tr></thead><tbody id="tbody"></tbody></table>

<script>
let ALL=[];
function fmt(v,d=2){return v!=null?Number(v).toFixed(d):'—';}
function pnl(v){if(v==null)return'—';return`<span class="${v>=0?'g':'r'}">${v>=0?'+':''}${Number(v).toFixed(2)}%</span>`;}

async function load(){
  const r=await fetch('/api/history');const d=await r.json();
  ALL=d.signals||[];const s=d.summary;
  document.getElementById('s-total').textContent=s.total;
  const wrEl=document.getElementById('s-wr');
  wrEl.textContent=s.win_rate.toFixed(1)+'%';
  wrEl.className='stat-val '+(s.win_rate>=40?'g':'r');
  const pnlEl=document.getElementById('s-pnl');
  pnlEl.textContent=(s.avg_pnl>=0?'+':'')+fmt(s.avg_pnl)+'%';
  pnlEl.className='stat-val '+(s.avg_pnl>=0?'g':'r');
  const tEl=document.getElementById('s-tpnl');
  tEl.textContent='₹'+fmt(s.total_pnl);
  tEl.className='stat-val '+(s.total_pnl>=0?'g':'r');
  const stocks=[...new Set(ALL.map(s=>s.name))].sort();
  const sel=document.getElementById('f-stock');
  stocks.forEach(n=>{const o=document.createElement('option');o.value=n;o.textContent=n;sel.appendChild(o);});
  applyFilters();
}
function applyFilters(){
  const outcome=document.getElementById('f-outcome').value;
  const stock=document.getElementById('f-stock').value;
  const date=document.getElementById('f-date').value;
  const sort=document.getElementById('f-sort').value;
  let rows=ALL.filter(s=>{
    if(outcome&&s.outcome!==outcome)return false;
    if(stock&&s.name!==stock)return false;
    if(date){const d=new Date(s.time).toLocaleDateString('en-CA',{timeZone:'Asia/Kolkata'});if(d!==date)return false;}
    return true;
  });
  rows.sort((a,b)=>{
    if(sort==='time_asc')return new Date(a.time)-new Date(b.time);
    if(sort==='pnl_desc')return(b.pnl_pct||0)-(a.pnl_pct||0);
    if(sort==='pnl_asc')return(a.pnl_pct||0)-(b.pnl_pct||0);
    if(sort==='conf_desc')return b.confidence-a.confidence;
    return new Date(b.time)-new Date(a.time);
  });
  document.getElementById('row-count').textContent=`Showing ${rows.length} of ${ALL.length} signals`;
  document.getElementById('tbody').innerHTML=rows.map(s=>{
    const ist=new Date(s.time).toLocaleString('en-IN',{timeZone:'Asia/Kolkata',hour12:false,day:'2-digit',month:'short',hour:'2-digit',minute:'2-digit'});
    return`<tr>
      <td style="font-family:'JetBrains Mono',monospace;font-size:12px;">${ist}</td>
      <td style="font-weight:600;color:var(--accent);">${s.name||s.token}</td>
      <td><span style="color:${s.direction==='BUY'?'var(--green)':'var(--red)'};">${s.direction}</span></td>
      <td>₹${fmt(s.entry)}</td><td class="r">₹${fmt(s.stop)}</td><td class="g">₹${fmt(s.target)}</td>
      <td>${s.exit?'₹'+fmt(s.exit):'—'}</td>
      <td>${pnl(s.pnl_pct)}</td>
      <td style="font-family:'JetBrains Mono',monospace;">${fmt((s.confidence||0)*100,1)}%</td>
      <td style="color:var(--muted);">${s.rr?'1:'+fmt(s.rr,1):'—'}</td>
      <td><span class="badge ${s.outcome}">${s.outcome}</span></td>
    </tr>`;
  }).join('');
}
load();
</script>
</body></html>"""

# ── Routes ────────────────────────────────────────────────────────────────────

async def handle_index(request):
    return web.Response(text=MAIN_HTML, content_type="text/html")

async def handle_hourly_page(request):
    return web.Response(text=HOURLY_HTML, content_type="text/html")

async def handle_history_page(request):
    return web.Response(text=HISTORY_HTML, content_type="text/html")

async def on_startup(app):
    app["redis"] = await aioredis.from_url("redis://localhost:6379", decode_responses=True)
    logger.info(f"Dashboard server started → http://localhost:{PORT}")

async def on_cleanup(app):
    await app["redis"].close()

def main():
    app = web.Application()
    app.router.add_get("/",            handle_index)
    app.router.add_get("/hourly",      handle_hourly_page)
    app.router.add_get("/history",     handle_history_page)
    app.router.add_get("/api/metrics", handle_metrics)
    app.router.add_get("/api/history", handle_history_api)
    app.router.add_get("/api/hourly",  handle_hourly_api)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    web.run_app(app, host="0.0.0.0", port=PORT, print=None)

if __name__ == "__main__":
    main()
