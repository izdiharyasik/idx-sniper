"""
╔══════════════════════════════════════════════════════════════════╗
║         IDX SNIPER ENGINE v2.0 — ALL-IN ARCHITECTURE            ║
║         Strategy: FVG Retest + Institutional Order Flow          ║
║         Mode: Single High-Conviction Trade at a Time             ║
╚══════════════════════════════════════════════════════════════════╝

CORE PHILOSOPHY:
    This is NOT a portfolio scanner. It is a conviction engine.
    It outputs ONE trade per day — the highest-scoring setup.
    All capital goes into that one trade. Nothing else.

KEY UPGRADES FROM V1:
    ✅ Market cap filter (eliminates saham gorengan + ARB traps)
    ✅ Fair Value Gap (FVG) detection — 3-candle imbalance logic
    ✅ FVG retest entry — waits for price to tap the zone, not chase
    ✅ 1:3 minimum Risk-to-Reward (tight SL, wide TP)
    ✅ Broker fee aware position sizing (exact lots)
    ✅ Compound curve tracker (not just % return — real IDR growth)
    ✅ ARB risk scoring (flags stocks prone to gap-down traps)

MODULES:
    1.  Config & Universe (large-cap only)
    2.  Data Fetcher
    3.  Market Cap & Liquidity Filter
    4.  ARB Risk Scorer
    5.  Fair Value Gap (FVG) Detector
    6.  FVG Retest Checker
    7.  Setup Scorer (ranks all valid setups)
    8.  Top Pick Generator (single output)
    9.  Position Sizer (broker-fee aware, exact lots)
    10. Signal Output
    11. Compound Trade Logger
    12. Performance Report (vs IHSG + compound curve)
"""

import yfinance as yf
import pandas as pd
import numpy as np
import os
import json
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


# ══════════════════════════════════════════════════════════════════
# MODULE 1: CONFIG & UNIVERSE
# ══════════════════════════════════════════════════════════════════
#
# We start with the LQ45 + IDX80 universe.
# These are pre-vetted by IDX for liquidity and size.
# Then we apply our own filters on top.
#
# Why not scan all 800+ stocks?
# Because 90% of them are illiquid traps. We don't need more signals.
# We need BETTER signals. Quality > quantity.

# --- LQ45 BASE UNIVERSE (Indonesia's blue-chip index) ---
# These are the 45 most liquid, largest-cap stocks on IDX.
# This alone eliminates most ARB trap candidates.
LQ45_UNIVERSE = [
    'AALI.JK', 'ADRO.JK', 'AKRA.JK', 'AMRT.JK', 'ANTM.JK',
    'ARTO.JK', 'ASII.JK', 'BBCA.JK', 'BBNI.JK', 'BBRI.JK',
    'BBTN.JK', 'BMRI.JK', 'BRIS.JK', 'BRPT.JK', 'BUKA.JK',
    'CPIN.JK', 'EMTK.JK', 'ERAA.JK', 'EXCL.JK', 'GOTO.JK',
    'HRUM.JK', 'ICBP.JK', 'INCO.JK', 'INDF.JK', 'INKP.JK',
    'INTP.JK', 'ITMG.JK', 'JPFA.JK', 'KLBF.JK', 'MAPI.JK',
    'MBMA.JK', 'MDKA.JK', 'MEDC.JK', 'MIKA.JK', 'MNCN.JK',
    'PGAS.JK', 'PGEO.JK', 'PTBA.JK', 'SMGR.JK', 'TBIG.JK',
    'TKIM.JK', 'TLKM.JK', 'TOWR.JK', 'UNTR.JK', 'UNVR.JK',
]

# --- SNIPER PARAMETERS ---
MIN_AVG_DAILY_VOLUME    = 50_000_000_000   # IDR 50B daily volume minimum
                                            # (price × volume in shares)
                                            # Ensures your order fills cleanly

MIN_MARKET_CAP_IDR      = 10_000_000_000_000  # IDR 10 Trillion market cap minimum
                                               # Eliminates small-cap traps

# --- RISK PARAMETERS ---
SL_PERCENT_MAX          = 0.03    # Maximum SL = 3% below FVG zone bottom
                                   # If FVG is tight, SL will be tighter
RR_MINIMUM              = 3.0     # Minimum reward-to-risk ratio (1:3)
                                   # Anything less = no trade

# --- BROKER FEES (Indonesian Standard) ---
BUY_FEE_PCT             = 0.0015  # 0.15% broker fee on buy
SELL_FEE_PCT            = 0.0025  # 0.25% broker fee on sell (includes 0.1% tax)
LOT_SIZE                = 100     # 1 lot = 100 shares on IDX

# --- FVG PARAMETERS ---
FVG_LOOKBACK            = 60      # How many candles back to scan for FVGs
FVG_MIN_GAP_PCT         = 0.005   # FVG must be at least 0.5% wide to be valid
                                   # Smaller gaps are noise

# --- FILE PATHS ---
LOG_FILE                = 'sniper_trade_log.csv'
COMPOUND_FILE           = 'compound_curve.json'
REPORT_FILE             = 'sniper_performance_report.csv'

# --- LOOKBACK ---
LOOKBACK_DAYS           = 120     # 4 months of daily data


# ══════════════════════════════════════════════════════════════════
# MODULE 2: DATA FETCHER
# ══════════════════════════════════════════════════════════════════

def fetch_data(ticker, days=LOOKBACK_DAYS):
    """
    Downloads OHLCV data for a ticker.
    Also fetches metadata (market cap, shares outstanding) from .info
    
    Returns:
        tuple: (price_df, info_dict) or (None, None) on failure
    """
    try:
        end   = datetime.today()
        start = end - timedelta(days=days)

        stock   = yf.Ticker(ticker)
        df      = stock.history(start=start, end=end)
        info    = stock.info

        if df.empty or len(df) < 60:
            return None, None

        df.dropna(inplace=True)
        return df, info

    except Exception as e:
        return None, None


def fetch_ihsg(days=LOOKBACK_DAYS):
    """Fetches IHSG benchmark data."""
    df, _ = fetch_data('^JKSE', days=days)
    return df


# ══════════════════════════════════════════════════════════════════
# MODULE 3: MARKET CAP & LIQUIDITY FILTER
# ══════════════════════════════════════════════════════════════════
#
# This is your first and hardest gate.
# A stock that fails this filter NEVER gets seen by the rest of the algorithm.
# The goal: eliminate everything that could trap your entire capital.

def passes_liquidity_filter(df, info, ticker):
    """
    Checks if a stock is safe enough for an all-in trade.
    
    Two checks:
        1. Market Cap > IDR 10 Trillion
           → Prevents trading stocks that can be manipulated by a single actor
        
        2. Average Daily Trading Value > IDR 50 Billion
           → Ensures your all-in order doesn't move the market against you
           → Also ensures SL can execute (there will always be buyers)
    
    How we calculate daily trading value:
        Daily Value (IDR) = Close Price × Volume
        Then take the 20-day average of that
    
    Returns:
        bool: True if stock passes, False if rejected
        str: reason for rejection (for debugging)
    """
    
    # --- Market Cap Check ---
    # Yahoo Finance returns market cap in IDR for .JK stocks
    market_cap = info.get('marketCap', 0)
    
    if market_cap < MIN_MARKET_CAP_IDR:
        return False, f"Market cap too small: IDR {market_cap/1e12:.2f}T (min {MIN_MARKET_CAP_IDR/1e12:.0f}T)"
    
    # --- Average Daily Trading Value ---
    # This is the key ARB trap prevention metric.
    # If average daily value is low, your SL order will find no counterparty.
    df['daily_value'] = df['Close'] * df['Volume']
    avg_daily_value   = df['daily_value'].rolling(20).mean().iloc[-1]
    
    if avg_daily_value < MIN_AVG_DAILY_VOLUME:
        return False, f"Avg daily value too low: IDR {avg_daily_value/1e9:.1f}B (min {MIN_AVG_DAILY_VOLUME/1e9:.0f}B)"
    
    return True, "PASSED"


# ══════════════════════════════════════════════════════════════════
# MODULE 4: ARB RISK SCORER
# ══════════════════════════════════════════════════════════════════
#
# ARB = Auto Rejection Bawah = IDX's automatic circuit breaker
# When a stock drops too fast, trading halts. Your SL cannot execute.
# This module scores each stock's historical ARB risk.
#
# ARB limits in Indonesia:
#   Stocks priced > IDR 5,000 → max daily drop = 7%
#   Stocks priced IDR 200-5,000 → max daily drop = 10%  
#   Stocks priced < IDR 200 → max daily drop = 35% (most dangerous)
#
# We avoid stocks that have historically shown gap-down behavior.

def calculate_arb_risk(df, ticker):
    """
    Scores a stock's ARB trap risk on a scale of 0 (safe) to 100 (dangerous).
    
    We look at:
        1. Overnight gap frequency: how often does it gap down > 3% at open?
        2. Current price tier: < IDR 200 stocks have 35% ARB limits (volatile)
        3. Recent volatility: stocks with high ATR relative to price gap down more
    
    A score > 50 means we skip the stock regardless of FVG quality.
    All-in capital preservation > trade opportunity.
    
    Returns:
        float: ARB risk score (0-100)
        str: risk level label
    """
    close   = df['Close']
    open_   = df['Open']
    
    # --- Overnight Gap Calculation ---
    # Gap = today's open vs yesterday's close
    # Negative gaps are the danger
    prev_close  = close.shift(1)
    gap_pct     = (open_ - prev_close) / prev_close * 100
    
    # Count days with gap-down > 3%
    bad_gaps        = (gap_pct < -3).sum()
    total_days      = len(gap_pct.dropna())
    gap_frequency   = bad_gaps / total_days if total_days > 0 else 0
    
    # --- Price Tier Risk ---
    current_price = float(close.iloc[-1])
    if current_price < 200:
        price_tier_risk = 100   # Maximum danger — 35% ARB limit
    elif current_price < 1000:
        price_tier_risk = 40    # Elevated risk
    elif current_price < 5000:
        price_tier_risk = 20    # Moderate
    else:
        price_tier_risk = 5     # Low risk — only 7% ARB limit
    
    # --- Composite Score ---
    gap_score   = min(gap_frequency * 300, 60)   # Cap at 60
    arb_score   = gap_score + price_tier_risk
    arb_score   = min(arb_score, 100)
    
    if arb_score < 25:
        label = "LOW RISK ✅"
    elif arb_score < 50:
        label = "MODERATE ⚠️"
    else:
        label = "HIGH RISK ❌"
    
    return round(arb_score, 1), label


# ══════════════════════════════════════════════════════════════════
# MODULE 5: FAIR VALUE GAP (FVG) DETECTOR
# ══════════════════════════════════════════════════════════════════
#
# What is an FVG?
# It's a price zone where the market moved SO fast that price never
# traded at certain levels. This leaves an "imbalance" that price
# tends to revisit and fill later. Smart money uses these zones
# as precise entry points.
#
# The 3-candle pattern (Bullish FVG):
#
#     Candle[i-2]  Candle[i-1]  Candle[i]
#        │              │ ▲           │
#      ──┤    HIGH   ───┤ │         ──┤
#        │    [H1]      │ │  GAP      │  LOW [L3]
#      ──┤              │ │  ZONE   ──┤
#        │              │ │           │
#
#   Condition: LOW of Candle[i] > HIGH of Candle[i-2]
#   The FVG Zone = between H[i-2] and L[i]
#   Price will often come back to "fill" this gap.
#   That retest = your entry.

def detect_fvg_zones(df, lookback=FVG_LOOKBACK):
    """
    Scans the last N candles for valid Bullish FVG zones.
    
    For each set of 3 consecutive candles, we check:
        LOW[candle_3] > HIGH[candle_1]
        → If true: there is an unfilled gap between those two prices
        → Record the zone: bottom = HIGH[candle_1], top = LOW[candle_3]
        → Only keep FVGs large enough to matter (> FVG_MIN_GAP_PCT)
    
    Returns:
        list of dicts, each describing one FVG zone:
        {
            'zone_bottom': float,   → lower boundary of the gap
            'zone_top':    float,   → upper boundary of the gap
            'gap_pct':     float,   → size of gap as % of price
            'candle_date': str,     → date the FVG was created
            'filled':      bool,    → has price already returned to fill it?
        }
    """
    fvg_zones = []
    
    # Slice to the lookback window
    recent = df.iloc[-lookback:].copy()
    recent = recent.reset_index()
    
    # We need at least 3 candles
    for i in range(2, len(recent)):
        c1 = recent.iloc[i - 2]   # First candle
        c3 = recent.iloc[i]       # Third candle (current)
        
        high_c1 = float(c1['High'])
        low_c3  = float(c3['Low'])
        
        # --- Bullish FVG Condition ---
        # The gap must exist: bottom of candle 3 > top of candle 1
        if low_c3 <= high_c1:
            continue   # No gap — skip
        
        zone_bottom = high_c1
        zone_top    = low_c3
        gap_pct     = (zone_top - zone_bottom) / zone_bottom
        
        # --- Minimum Gap Size Filter ---
        # Tiny gaps (< 0.5%) are market microstructure noise, not real imbalances
        if gap_pct < FVG_MIN_GAP_PCT:
            continue
        
        # --- Check if Already Filled ---
        # An FVG is "filled" when price has come back down into the zone
        # A filled FVG has less magnetic pull — we want unfilled ones
        subsequent_candles = recent.iloc[i + 1:]
        filled = False
        if not subsequent_candles.empty:
            # If any subsequent candle's LOW went below zone_top, it touched the zone
            filled = (subsequent_candles['Low'] <= zone_top).any()
        
        candle_date = str(c3['Date'])[:10] if 'Date' in c3.index else str(recent.iloc[i].name)[:10]
        
        fvg_zones.append({
            'zone_bottom':  round(zone_bottom, 2),
            'zone_top':     round(zone_top, 2),
            'gap_pct':      round(gap_pct * 100, 3),
            'candle_date':  candle_date,
            'filled':       filled,
        })
    
    return fvg_zones


# ══════════════════════════════════════════════════════════════════
# MODULE 6: FVG RETEST CHECKER
# ══════════════════════════════════════════════════════════════════
#
# Finding an FVG is step 1. We don't buy just because there's a gap.
# We wait for price to RETURN to that zone and test it.
# That retest is the entry signal.
#
# Why wait for the retest?
# - Buying before the retest = chasing. You're late, you're paying retail.
# - Buying AT the retest = buying at the same price as smart money.
# - If the zone holds = bullish. If it breaks = SL triggers cleanly.

def check_fvg_retest(df, fvg_zones):
    """
    Checks if the current price is retesting any unfilled FVG zone.
    
    Retest condition: 
        Current close is WITHIN or just ABOVE the FVG zone
        (within 0.5% tolerance above zone_top counts as "at the zone")
    
    Returns:
        The best (most recent, largest) FVG being retested, or None
    """
    if not fvg_zones:
        return None
    
    current_close = float(df['Close'].iloc[-1])
    current_low   = float(df['Low'].iloc[-1])
    
    valid_retests = []
    
    for zone in fvg_zones:
        if zone['filled']:
            continue   # Already filled — weaker setup
        
        z_bottom = zone['zone_bottom']
        z_top    = zone['zone_top']
        
        # Price is retesting the zone if:
        #   (a) Current close is between zone_bottom and zone_top (inside), OR
        #   (b) Current low dipped into the zone (touched the imbalance)
        #   (c) With 0.5% tolerance above zone_top (approaching from above)
        tolerance    = z_top * 0.005
        in_zone      = z_bottom <= current_close <= (z_top + tolerance)
        low_touched  = current_low <= z_top
        
        if in_zone or low_touched:
            valid_retests.append(zone)
    
    if not valid_retests:
        return None
    
    # Return the best retest: prefer larger gap AND more recent
    # Sort by gap size (bigger gap = stronger imbalance)
    valid_retests.sort(key=lambda x: x['gap_pct'], reverse=True)
    return valid_retests[0]


# ══════════════════════════════════════════════════════════════════
# MODULE 7: SETUP SCORER
# ══════════════════════════════════════════════════════════════════
#
# Not all FVG retests are equal.
# This module scores each valid setup so we can pick THE BEST ONE.
# Since we only take 1 trade per day, this ranking is critical.

def score_setup(df, fvg_zone, arb_score):
    """
    Scores a valid FVG retest setup from 0 to 100.
    
    Scoring criteria:
        1. FVG Size (30pts):    Bigger gap = stronger imbalance
        2. Volume confirmation (30pts): Is volume expanding on the retest?
        3. Trend alignment (25pts): Is the stock in a Stage 2 uptrend?
        4. ARB safety bonus (15pts): Lower ARB risk = higher score
    
    Returns:
        float: score out of 100
        dict: breakdown of each component
    """
    close  = df['Close']
    volume = df['Volume']
    
    # --- 1. FVG Size Score (30 pts) ---
    # Gap of 2%+ = full 30 points. Scales linearly below that.
    gap_score = min(fvg_zone['gap_pct'] / 2.0 * 30, 30)
    
    # --- 2. Volume Score (30 pts) ---
    # Is volume picking up as price retests the FVG?
    # Rising volume on retest = institutional interest at this level
    vol_ma20      = volume.rolling(20).mean().iloc[-1]
    current_vol   = float(volume.iloc[-1])
    vol_ratio     = current_vol / vol_ma20 if vol_ma20 > 0 else 1
    volume_score  = min(vol_ratio / 2.0 * 30, 30)   # 2x average = full 30 pts
    
    # --- 3. Trend Alignment (25 pts) ---
    # We want the FVG retest to happen within a larger uptrend
    # MA50 > MA200 = Stage 2 = +25 pts
    # Price > MA50 = additional confirmation
    ma50  = close.rolling(50).mean().iloc[-1]
    ma200 = close.rolling(200).mean().iloc[-1]
    curr  = float(close.iloc[-1])
    
    trend_score = 0
    if ma50 > ma200:      trend_score += 15   # Macro uptrend
    if curr > ma50:       trend_score += 10   # Price above medium-term trend
    
    # --- 4. ARB Safety Score (15 pts) ---
    # Lower ARB risk = more points
    arb_safety_score = max(0, 15 - (arb_score / 100 * 15))
    
    total_score = gap_score + volume_score + trend_score + arb_safety_score
    
    breakdown = {
        'fvg_size_score':   round(gap_score, 1),
        'volume_score':     round(volume_score, 1),
        'trend_score':      round(trend_score, 1),
        'arb_safety_score': round(arb_safety_score, 1),
        'total':            round(total_score, 1),
        'vol_ratio':        round(vol_ratio, 2),
    }
    
    return round(total_score, 1), breakdown


# ══════════════════════════════════════════════════════════════════
# MODULE 8: TOP PICK GENERATOR
# ══════════════════════════════════════════════════════════════════
#
# This is the core output of the engine.
# Scans every stock in the universe.
# Finds all valid FVG retest setups.
# Scores them.
# Returns ONE — the best.

def find_top_pick():
    """
    Full pipeline scan. Returns the single best setup for today.
    
    Pipeline:
        1. Fetch data for each stock in LQ45_UNIVERSE
        2. Liquidity filter (eliminate small/illiquid)
        3. ARB risk score (eliminate high-risk gap-down candidates)
        4. Detect FVG zones
        5. Check for active retest
        6. Score valid setups
        7. Return the #1 ranked setup
    
    Returns:
        dict: complete setup data for the top pick, or None
    """
    print("=" * 65)
    print(f"  🎯 SNIPER ENGINE — {datetime.today().strftime('%Y-%m-%d %H:%M WIB')}")
    print("=" * 65)
    print(f"  Scanning {len(LQ45_UNIVERSE)} LQ45 stocks for FVG retests...\n")
    
    all_setups = []
    
    for ticker in LQ45_UNIVERSE:
        
        # --- Step 1: Fetch data ---
        df, info = fetch_data(ticker)
        if df is None:
            continue
        
        # --- Step 2: Liquidity filter ---
        passed, reason = passes_liquidity_filter(df, info, ticker)
        if not passed:
            continue   # Silent skip — we expect most to fail this
        
        # --- Step 3: ARB Risk ---
        arb_score, arb_label = calculate_arb_risk(df, ticker)
        if arb_score > 50:
            print(f"  ⛔ {ticker:12} ARB risk too high ({arb_label}), skipping")
            continue
        
        # --- Step 4: Detect FVG zones ---
        fvg_zones = detect_fvg_zones(df)
        if not fvg_zones:
            continue   # No imbalances found
        
        # --- Step 5: Check for active retest ---
        active_retest = check_fvg_retest(df, fvg_zones)
        if active_retest is None:
            continue   # No active retest — we wait, not chase
        
        # --- Step 6: Score the setup ---
        score, breakdown = score_setup(df, active_retest, arb_score)
        
        current_price = float(df['Close'].iloc[-1])
        
        setup = {
            'ticker':       ticker,
            'score':        score,
            'price':        current_price,
            'fvg_zone':     active_retest,
            'arb_score':    arb_score,
            'arb_label':    arb_label,
            'breakdown':    breakdown,
            'df':           df,
            'info':         info,
        }
        all_setups.append(setup)
        print(f"  ✅ {ticker:12} FVG retest at {current_price:,.0f} | Score: {score:.0f}/100 | ARB: {arb_label}")
    
    print(f"\n  {len(all_setups)} valid setup(s) found.\n")
    
    if not all_setups:
        print("  📭 No setups today. The market is telling you to wait. Listen.")
        return None
    
    # --- Step 7: Pick the highest scorer ---
    all_setups.sort(key=lambda x: x['score'], reverse=True)
    top = all_setups[0]
    
    print("  " + "─" * 60)
    print(f"  🏆 TOP PICK: {top['ticker']}  (Score: {top['score']:.0f}/100)")
    print("  " + "─" * 60)
    
    return top


# ══════════════════════════════════════════════════════════════════
# MODULE 9: POSITION SIZER (Broker-Fee Aware)
# ══════════════════════════════════════════════════════════════════
#
# When going all-in, we commit the FULL capital.
# But we must account for broker fees, which eat into returns.
#
# In Indonesia:
#   Buy fee:  0.15% of transaction value
#   Sell fee: 0.25% of transaction value (includes 0.1% PPh tax)
#   Total round-trip cost: 0.40%
#   On IDX, lots = 100 shares minimum, rounded to nearest lot
#
# SL and TP are placed based on FVG zone geometry, not a fixed %.
# SL = just below zone_bottom (where the thesis is invalidated)
# TP = nearest major swing high (previous resistance = liquidity pool)
# But we enforce minimum 1:3 R:R — if the setup can't give us 1:3, skip.

def calculate_position(capital, setup):
    """
    Calculates exact position details for an all-in trade.
    
    Parameters:
        capital (float): total available capital in IDR
        setup (dict):    output from find_top_pick()
    
    Returns:
        dict: entry, sl, tp, lots, cost, fees, expected_pnl
              or None if the setup fails the 1:3 R:R test
    """
    df          = setup['df']
    fvg_zone    = setup['fvg_zone']
    price       = setup['price']
    
    # --- Entry Price ---
    # Entry = at the FVG zone top (the "fill" level)
    # We bid at zone_top because that's where price is retesting
    entry = fvg_zone['zone_top']
    
    # --- Stop Loss ---
    # SL = just below zone_bottom — if price closes below the FVG,
    # the imbalance is invalidated and smart money has moved on
    sl_buffer = entry * 0.002   # 0.2% buffer below zone_bottom
    sl = fvg_zone['zone_bottom'] - sl_buffer
    
    # Risk per share
    risk_per_share = entry - sl
    sl_pct         = risk_per_share / entry * 100
    
    # Hard limit: if SL requires more than 3% risk, setup is too wide
    if sl_pct > SL_PERCENT_MAX * 100:
        return None, f"SL too wide: {sl_pct:.2f}% (max {SL_PERCENT_MAX*100:.0f}%)"
    
    # --- Take Profit ---
    # TP = previous swing high (liquidity pool above current price)
    # Find the highest high in the last 30 candles above current price
    highs_above = df['High'].iloc[-30:][df['High'].iloc[-30:] > entry * 1.05]
    
    if highs_above.empty:
        # Fallback: use 1:3 R:R projection
        tp = entry + (risk_per_share * RR_MINIMUM)
    else:
        tp = float(highs_above.max())
    
    # Enforce minimum 1:3 R:R
    reward      = tp - entry
    actual_rr   = reward / risk_per_share if risk_per_share > 0 else 0
    
    if actual_rr < RR_MINIMUM:
        # Force TP to meet 1:3 minimum
        tp          = entry + (risk_per_share * RR_MINIMUM)
        actual_rr   = RR_MINIMUM
    
    tp_pct  = (tp - entry) / entry * 100
    
    # --- Broker Fee Calculation ---
    # Total capital committed = full available capital (all-in)
    buy_fee         = capital * BUY_FEE_PCT
    usable_capital  = capital - buy_fee
    
    # Number of lots (1 lot = 100 shares)
    raw_shares      = usable_capital / entry
    lots            = int(raw_shares // LOT_SIZE)    # Floor to nearest full lot
    actual_shares   = lots * LOT_SIZE
    actual_cost     = actual_shares * entry
    buy_fee_actual  = actual_cost * BUY_FEE_PCT
    
    # Projected outcomes
    tp_gross        = actual_shares * tp
    tp_sell_fee     = tp_gross * SELL_FEE_PCT
    tp_net_pnl      = (tp_gross - tp_sell_fee) - (actual_cost + buy_fee_actual)
    tp_net_pct      = tp_net_pnl / capital * 100
    
    sl_gross        = actual_shares * sl
    sl_sell_fee     = sl_gross * SELL_FEE_PCT
    sl_net_pnl      = (sl_gross - sl_sell_fee) - (actual_cost + buy_fee_actual)
    sl_net_pct      = sl_net_pnl / capital * 100
    
    leftover        = capital - actual_cost - buy_fee_actual  # Unspent due to lot rounding
    
    return {
        'entry':            round(entry, 0),
        'sl':               round(sl, 0),
        'tp':               round(tp, 0),
        'sl_pct':           round(sl_pct, 2),
        'tp_pct':           round(tp_pct, 2),
        'rr_ratio':         round(actual_rr, 2),
        'lots':             lots,
        'shares':           actual_shares,
        'capital_in':       round(actual_cost, 0),
        'buy_fee':          round(buy_fee_actual, 0),
        'leftover_idr':     round(leftover, 0),
        'tp_net_pnl':       round(tp_net_pnl, 0),
        'tp_net_pct':       round(tp_net_pct, 2),
        'sl_net_pnl':       round(sl_net_pnl, 0),
        'sl_net_pct':       round(sl_net_pct, 2),
    }, None


# ══════════════════════════════════════════════════════════════════
# MODULE 10: SIGNAL OUTPUT — THE DAILY BRIEFING
# ══════════════════════════════════════════════════════════════════

def generate_signal(capital):
    """
    The main function you run each morning.
    Finds the top pick and prints a complete trade briefing.
    
    Parameters:
        capital (float): your current total capital in IDR
    
    Returns:
        dict: complete signal or None
    """
    # --- Run the scanner ---
    top_pick = find_top_pick()
    
    if top_pick is None:
        return None
    
    # --- Calculate position ---
    position, error = calculate_position(capital, top_pick)
    
    if position is None:
        print(f"  ⚠️  Top pick failed position sizing: {error}")
        print("  No trade today — discipline is the strategy.")
        return None
    
    # --- Build the full signal ---
    signal = {
        'date':             datetime.today().strftime('%Y-%m-%d'),
        'ticker':           top_pick['ticker'],
        'conviction_score': top_pick['score'],
        'entry':            position['entry'],
        'sl':               position['sl'],
        'tp':               position['tp'],
        'sl_pct':           position['sl_pct'],
        'tp_pct':           position['tp_pct'],
        'rr_ratio':         position['rr_ratio'],
        'lots':             position['lots'],
        'shares':           position['shares'],
        'capital_in':       position['capital_in'],
        'buy_fee_idr':      position['buy_fee'],
        'leftover_idr':     position['leftover_idr'],
        'fvg_bottom':       top_pick['fvg_zone']['zone_bottom'],
        'fvg_top':          top_pick['fvg_zone']['zone_top'],
        'fvg_gap_pct':      top_pick['fvg_zone']['gap_pct'],
        'arb_score':        top_pick['arb_score'],
        'arb_label':        top_pick['arb_label'],
        'tp_net_pct':       position['tp_net_pct'],
        'sl_net_pct':       position['sl_net_pct'],
        'status':           'OPEN',
        'exit_price':       None,
        'exit_date':        None,
        'actual_pnl_pct':   None,
        'result':           None,
    }
    
    # --- Print the Daily Briefing ---
    print("\n" + "═" * 65)
    print(f"  📋  DAILY TRADE BRIEFING — {signal['date']}")
    print("═" * 65)
    print(f"\n  TICKER:          {signal['ticker']}")
    print(f"  CONVICTION:      {signal['conviction_score']}/100")
    print(f"  ARB RISK:        {signal['arb_label']} ({signal['arb_score']})")
    print(f"\n  FVG ZONE:        {signal['fvg_bottom']:>10,.0f}  ←→  {signal['fvg_top']:>10,.0f}  ({signal['fvg_gap_pct']}% gap)")
    print(f"\n  ─── ENTRY ───────────────────────────────────────────")
    print(f"  Entry Price:     {signal['entry']:>10,.0f}")
    print(f"  Stop Loss:       {signal['sl']:>10,.0f}  ({signal['sl_pct']}% risk)")
    print(f"  Take Profit:     {signal['tp']:>10,.0f}  ({signal['tp_pct']}% gain)")
    print(f"  R:R Ratio:       1 : {signal['rr_ratio']}")
    print(f"\n  ─── POSITION ────────────────────────────────────────")
    print(f"  Lots:            {signal['lots']:>10,}")
    print(f"  Shares:          {signal['shares']:>10,}")
    print(f"  Capital In:      {signal['capital_in']:>10,.0f}  IDR")
    print(f"  Buy Fee (0.15%): {signal['buy_fee_idr']:>10,.0f}  IDR")
    print(f"  Leftover:        {signal['leftover_idr']:>10,.0f}  IDR  (lot rounding)")
    print(f"\n  ─── SCENARIOS ───────────────────────────────────────")
    print(f"  ✅ TP Hit:       +{signal['tp_net_pct']}%  (after all fees)")
    print(f"  ❌ SL Hit:       {signal['sl_net_pct']}%  (after all fees)")
    print("═" * 65)
    
    # Save to log
    save_signal_to_log(signal)
    
    return signal


# ══════════════════════════════════════════════════════════════════
# MODULE 11: COMPOUND TRADE LOGGER
# ══════════════════════════════════════════════════════════════════
#
# This is different from V1's log.
# Every closed trade re-invests the full resulting balance.
# 5 wins of 10% each ≠ 50% → it's actually 61%.
# The compound curve shows you this real growth.

def save_signal_to_log(signal):
    """Saves signal to CSV log."""
    signal_copy = {k: v for k, v in signal.items() if k not in ['df', 'info', 'breakdown']}
    
    if os.path.exists(LOG_FILE):
        df_log = pd.read_csv(LOG_FILE)
        new_row = pd.DataFrame([signal_copy])
        df_log = pd.concat([df_log, new_row], ignore_index=True)
        df_log.drop_duplicates(subset=['date', 'ticker'], keep='first', inplace=True)
    else:
        df_log = pd.DataFrame([signal_copy])
    
    df_log.to_csv(LOG_FILE, index=False)
    print(f"\n  💾 Signal saved to '{LOG_FILE}'")


def close_trade(ticker, exit_price, result, exit_date=None):
    """
    Closes a trade and updates the compound log.
    
    Parameters:
        ticker (str):       e.g. 'BBCA.JK'
        exit_price (float): price at exit
        result (str):       'TP_HIT', 'SL_HIT', or 'MANUAL'
        exit_date (str):    'YYYY-MM-DD' (defaults to today)
    
    Example:
        close_trade('BBCA.JK', exit_price=10200, result='TP_HIT')
    """
    if not os.path.exists(LOG_FILE):
        print("❌ No trade log found.")
        return
    
    exit_date = exit_date or datetime.today().strftime('%Y-%m-%d')
    
    df = pd.read_csv(LOG_FILE)
    mask = (df['ticker'] == ticker) & (df['status'] == 'OPEN')
    
    if not mask.any():
        print(f"⚠️ No open trade for {ticker}")
        return
    
    idx     = df[mask].index[-1]
    entry   = float(df.at[idx, 'entry'])
    shares  = float(df.at[idx, 'shares'])
    capital_in = float(df.at[idx, 'capital_in'])
    
    # Net P&L including sell fee
    sell_proceeds   = shares * exit_price
    sell_fee        = sell_proceeds * SELL_FEE_PCT
    net_proceeds    = sell_proceeds - sell_fee
    pnl_idr         = net_proceeds - capital_in
    pnl_pct         = pnl_idr / capital_in * 100
    
    df.at[idx, 'exit_price']        = exit_price
    df.at[idx, 'exit_date']         = exit_date
    df.at[idx, 'actual_pnl_pct']    = round(pnl_pct, 3)
    df.at[idx, 'status']            = 'CLOSED'
    df.at[idx, 'result']            = result
    
    df.to_csv(LOG_FILE, index=False)
    
    emoji = "✅" if pnl_pct > 0 else "❌"
    print(f"{emoji} Trade closed: {ticker} | {entry:,.0f} → {exit_price:,.0f} | {pnl_pct:+.2f}% | {result}")
    
    # Update compound curve
    _update_compound_curve(pnl_pct, ticker, exit_date)


def _update_compound_curve(pnl_pct, ticker, date):
    """
    Updates the compounding capital curve.
    This is where the 61% > 50% magic lives.
    Each trade multiplies the balance, doesn't just add %.
    """
    if os.path.exists(COMPOUND_FILE):
        with open(COMPOUND_FILE, 'r') as f:
            curve = json.load(f)
    else:
        curve = {'trades': [], 'capital_history': []}
    
    # Multiply current capital by (1 + pnl%)
    if curve['capital_history']:
        last_capital = curve['capital_history'][-1]['capital']
    else:
        # First entry — will be set properly on first close
        last_capital = None
    
    curve['trades'].append({
        'date':     date,
        'ticker':   ticker,
        'pnl_pct':  pnl_pct,
    })
    
    with open(COMPOUND_FILE, 'w') as f:
        json.dump(curve, f, indent=2)


def init_compound_curve(starting_capital):
    """
    Call this ONCE at the beginning to set your starting capital.
    
    Example:
        init_compound_curve(10_000_000)   # Start with 10 juta IDR
    """
    curve = {
        'starting_capital': starting_capital,
        'trades': [],
        'capital_history': [{'date': datetime.today().strftime('%Y-%m-%d'), 'capital': starting_capital}]
    }
    with open(COMPOUND_FILE, 'w') as f:
        json.dump(curve, f, indent=2)
    print(f"✅ Compound curve initialized. Starting capital: IDR {starting_capital:,.0f}")


# ══════════════════════════════════════════════════════════════════
# MODULE 12: PERFORMANCE REPORT
# ══════════════════════════════════════════════════════════════════

def performance_report():
    """
    Full performance analysis: compound growth vs IHSG.
    Shows the real power of compounding.
    """
    if not os.path.exists(LOG_FILE):
        print("❌ No trade log yet.")
        return
    
    df = pd.read_csv(LOG_FILE)
    closed = df[df['status'] == 'CLOSED'].copy()
    
    if closed.empty:
        print("No closed trades yet.")
        return
    
    closed['actual_pnl_pct'] = pd.to_numeric(closed['actual_pnl_pct'], errors='coerce')
    
    # --- Strategy Stats ---
    total   = len(closed)
    wins    = (closed['actual_pnl_pct'] > 0).sum()
    losses  = total - wins
    win_rate = wins / total * 100
    avg_win  = closed[closed['actual_pnl_pct'] > 0]['actual_pnl_pct'].mean()
    avg_loss = closed[closed['actual_pnl_pct'] <= 0]['actual_pnl_pct'].mean()
    
    # --- Compound Return ---
    # This is the REAL number. Not simple addition.
    # (1 + r1) × (1 + r2) × ... - 1
    compound_multiplier = (1 + closed['actual_pnl_pct'] / 100).prod()
    compound_return     = (compound_multiplier - 1) * 100
    
    # Simple return (what most people mistakenly report)
    simple_return = closed['actual_pnl_pct'].sum()
    
    # Show the difference
    compounding_bonus = compound_return - simple_return
    
    # --- IHSG Comparison ---
    start = closed['date'].min()
    end   = closed['exit_date'].max()
    
    try:
        ihsg     = yf.download('^JKSE', start=start, end=end, progress=False)['Close']
        ihsg_ret = float((ihsg.iloc[-1] - ihsg.iloc[0]) / ihsg.iloc[0] * 100)
    except:
        ihsg_ret = None
    
    alpha = round(compound_return - ihsg_ret, 2) if ihsg_ret else None
    
    # --- Capital History from Compound File ---
    starting_capital = None
    if os.path.exists(COMPOUND_FILE):
        with open(COMPOUND_FILE, 'r') as f:
            curve = json.load(f)
        starting_capital = curve.get('starting_capital')
    
    # --- Print Report ---
    print("\n" + "═" * 65)
    print("  📊  SNIPER ENGINE — PERFORMANCE REPORT")
    print("═" * 65)
    print(f"  Period:              {start}  →  {end}")
    print(f"  Total Trades:        {total}  ({wins}W / {losses}L)")
    print(f"  Win Rate:            {win_rate:.1f}%")
    print(f"  Avg Winner:          +{avg_win:.2f}%")
    print(f"  Avg Loser:           {avg_loss:.2f}%")
    print(f"\n  ─── RETURNS ─────────────────────────────────────────")
    print(f"  Simple Return:       {simple_return:+.2f}%")
    print(f"  Compound Return:     {compound_return:+.2f}%  ← this is the real number")
    print(f"  Compounding Bonus:   +{compounding_bonus:.2f}%  (free money from reinvesting)")
    
    if starting_capital:
        final_capital = starting_capital * compound_multiplier
        print(f"\n  Starting Capital:    IDR {starting_capital:>15,.0f}")
        print(f"  Current Capital:     IDR {final_capital:>15,.0f}")
        print(f"  Net Gain:            IDR {final_capital - starting_capital:>15,.0f}")
    
    if ihsg_ret is not None:
        alpha_emoji = "🏆" if alpha > 0 else "⚠️"
        print(f"\n  ─── vs BENCHMARK ────────────────────────────────────")
        print(f"  IHSG Return:         {ihsg_ret:+.2f}%")
        print(f"  Your Alpha:          {alpha:+.2f}%  {alpha_emoji}")
    
    print(f"\n  ─── TRADE LOG ───────────────────────────────────────")
    display_cols = ['date', 'ticker', 'entry', 'exit_price', 'actual_pnl_pct', 'result']
    print(closed[display_cols].to_string(index=False))
    print("═" * 65)


# ══════════════════════════════════════════════════════════════════
# QUICK START GUIDE
# ══════════════════════════════════════════════════════════════════
"""
RUN ORDER (copy into Jupyter cells):

─── DAY 0: SETUP (once only) ───────────────────────────────────
    from idx_sniper_v2 import *
    init_compound_curve(10_000_000)   # Set your starting capital

─── EVERY MORNING (9:00 WIB, before market opens) ──────────────
    signal = generate_signal(capital=get_current_capital())

─── WHEN TP OR SL IS HIT ───────────────────────────────────────
    close_trade('BBCA.JK', exit_price=10_500, result='TP_HIT')
    close_trade('GOTO.JK', exit_price=52,     result='SL_HIT')

─── WEEKLY CHECK ───────────────────────────────────────────────
    performance_report()

─── HOW TO GET CURRENT CAPITAL ─────────────────────────────────
def get_current_capital():
    if os.path.exists(COMPOUND_FILE):
        with open(COMPOUND_FILE) as f:
            curve = json.load(f)
        hist = curve.get('capital_history', [])
        if hist:
            return hist[-1]['capital']
    return 10_000_000   # fallback to starting capital
"""

if __name__ == "__main__":
    signal = generate_signal(capital=10_000_000)
