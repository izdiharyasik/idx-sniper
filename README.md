# 🎯 IDX Sniper Engine

A high-conviction swing trading signal engine for the Indonesia Stock Exchange (IDX).

**Strategy:** FVG (Fair Value Gap) retest entries on LQ45 large-cap stocks.  
**Output:** One trade per day — entry, stop loss, take profit, position size.  
**Benchmark:** IHSG (Jakarta Composite Index).

---

## Features

- 🔍 Scans LQ45 universe daily for FVG retest setups
- 🛡️ ARB trap protection — filters illiquid stocks automatically
- 💰 Broker-fee-aware position sizing (exact lots)
- 📊 Compound return tracker vs IHSG
- 🖥️ Streamlit dashboard

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

## File Structure

```
├── app.py                 # Streamlit dashboard
├── idx_sniper_v2.py       # Core engine
├── requirements.txt
└── .gitignore
```

## Disclaimer

For educational and personal use only. Not financial advice.
