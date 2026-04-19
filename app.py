"""
IDX Sniper Engine — Streamlit Dashboard
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import os
import sys
from datetime import datetime

# ── Page config (must be first Streamlit call) ──────────────────
st.set_page_config(
    page_title="IDX Sniper",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Dark sidebar */
section[data-testid="stSidebar"] {
    background: #0a0a0f;
    border-right: 1px solid #1e1e2e;
}

/* Metric cards */
div[data-testid="metric-container"] {
    background: #0d1117;
    border: 1px solid #21262d;
    border-radius: 8px;
    padding: 16px;
}

/* Signal box */
.signal-box {
    background: linear-gradient(135deg, #0d1117 0%, #161b22 100%);
    border: 1px solid #30363d;
    border-left: 4px solid #00ff88;
    border-radius: 8px;
    padding: 24px;
    margin: 16px 0;
    font-family: 'Space Mono', monospace;
    font-size: 13px;
}

.signal-box.warning {
    border-left-color: #ff9500;
}

.signal-box.danger {
    border-left-color: #ff3b30;
}

.ticker-badge {
    display: inline-block;
    background: #00ff88;
    color: #000;
    font-family: 'Space Mono', monospace;
    font-weight: 700;
    font-size: 18px;
    padding: 4px 16px;
    border-radius: 4px;
    margin-bottom: 16px;
}

.score-ring {
    font-family: 'Space Mono', monospace;
    font-size: 36px;
    font-weight: 700;
    color: #00ff88;
}

.label {
    color: #8b949e;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 2px;
}

.value {
    font-family: 'Space Mono', monospace;
    font-size: 15px;
    color: #e6edf3;
    margin-bottom: 12px;
}

.green { color: #00ff88; }
.red   { color: #ff3b30; }
.dim   { color: #8b949e; }

/* Buttons */
.stButton > button {
    background: #00ff88;
    color: #000;
    font-family: 'Space Mono', monospace;
    font-weight: 700;
    border: none;
    border-radius: 6px;
    padding: 10px 24px;
    transition: all 0.2s;
}
.stButton > button:hover {
    background: #00cc6a;
    transform: translateY(-1px);
    box-shadow: 0 4px 16px rgba(0,255,136,0.3);
}

/* No signal box */
.no-signal {
    background: #0d1117;
    border: 1px dashed #30363d;
    border-radius: 8px;
    padding: 48px;
    text-align: center;
    color: #8b949e;
    font-family: 'Space Mono', monospace;
}
</style>
""", unsafe_allow_html=True)

# ── Import Engine ────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
try:
    from idx_sniper_v2 import (
        find_top_pick, calculate_position, generate_signal,
        close_trade, init_compound_curve, performance_report,
        LOG_FILE, COMPOUND_FILE, BUY_FEE_PCT, SELL_FEE_PCT, LOT_SIZE
    )
    ENGINE_LOADED = True
except ImportError as e:
    ENGINE_LOADED = False
    ENGINE_ERROR = str(e)

# ── Session state defaults ───────────────────────────────────────
if 'last_signal'  not in st.session_state: st.session_state.last_signal  = None
if 'scan_done'    not in st.session_state: st.session_state.scan_done    = False
if 'capital'      not in st.session_state: st.session_state.capital      = 10_000_000


# ════════════════════════════════════════════════════════════════
# SIDEBAR NAVIGATION
# ════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style='padding: 8px 0 24px 0;'>
        <span style='font-family: Space Mono; font-size: 20px; font-weight: 700; color: #00ff88;'>
            🎯 IDX SNIPER
        </span><br>
        <span style='font-family: DM Sans; font-size: 11px; color: #8b949e; letter-spacing: 2px; text-transform: uppercase;'>
            High-Conviction Engine
        </span>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["🔍 Scanner", "📋 Open Trades", "📊 Performance"],
        label_visibility="collapsed"
    )

    st.markdown("---")

    # Capital input
    st.markdown('<p class="label">Trading Capital (IDR)</p>', unsafe_allow_html=True)
    capital_input = st.number_input(
        "Capital",
        min_value=1_000_000,
        max_value=10_000_000_000,
        value=st.session_state.capital,
        step=1_000_000,
        format="%d",
        label_visibility="collapsed"
    )
    st.session_state.capital = capital_input
    st.markdown(f'<p class="dim" style="font-size:12px;">IDR {capital_input:,.0f}</p>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(f'<p class="dim" style="font-size:11px;">{datetime.today().strftime("%A, %d %b %Y")}</p>', unsafe_allow_html=True)
    st.markdown('<p class="dim" style="font-size:11px;">IDX trading hours: 09:00–16:00 WIB</p>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════
# ENGINE CHECK
# ════════════════════════════════════════════════════════════════

if not ENGINE_LOADED:
    st.error(f"⚠️ Engine failed to load: `{ENGINE_ERROR}`")
    st.info("Make sure `idx_sniper_v2.py` is in the same folder as `app.py`")
    st.stop()


# ════════════════════════════════════════════════════════════════
# PAGE 1: SCANNER
# ════════════════════════════════════════════════════════════════

if page == "🔍 Scanner":

    st.markdown("## 🔍 Daily Scanner")
    st.markdown('<p class="dim">Scans LQ45 universe for FVG retest setups. Run this before 09:00 WIB.</p>', unsafe_allow_html=True)

    st.markdown("---")

    col_btn, col_init = st.columns([2, 1])

    with col_btn:
        run_scan = st.button("▶  RUN SCANNER", use_container_width=True)

    with col_init:
        if st.button("⚙  Init Capital", use_container_width=True):
            init_compound_curve(st.session_state.capital)
            st.success(f"Capital initialized: IDR {st.session_state.capital:,.0f}")

    # ── Run the scan ─────────────────────────────────────────────
    if run_scan:
        with st.spinner("Scanning LQ45 universe for FVG setups... (this takes ~60 seconds)"):
            try:
                top_pick = find_top_pick()

                if top_pick is None:
                    st.session_state.last_signal = None
                    st.session_state.scan_done   = True
                else:
                    position, error = calculate_position(st.session_state.capital, top_pick)

                    if position is None:
                        st.session_state.last_signal = None
                        st.warning(f"Top pick found but position sizing failed: {error}")
                    else:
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
                            'breakdown':        top_pick['breakdown'],
                        }
                        st.session_state.last_signal = signal
                        st.session_state.scan_done   = True

            except Exception as e:
                st.error(f"Scanner error: {e}")
                st.exception(e)

    # ── Display result ───────────────────────────────────────────
    if st.session_state.scan_done:

        signal = st.session_state.last_signal

        if signal is None:
            st.markdown("""
            <div class="no-signal">
                <div style="font-size: 32px; margin-bottom: 12px;">📭</div>
                <div style="font-size: 16px; margin-bottom: 8px;">No setups today</div>
                <div style="font-size: 12px;">No FVG retests found in LQ45 universe.<br>
                The market is telling you to wait. That's a valid trade decision.</div>
            </div>
            """, unsafe_allow_html=True)

        else:
            # Score color
            score = signal['conviction_score']
            score_color = "#00ff88" if score >= 70 else "#ff9500" if score >= 50 else "#ff3b30"
            arb_color   = "#00ff88" if signal['arb_score'] < 25 else "#ff9500" if signal['arb_score'] < 50 else "#ff3b30"

            # ── Header ────────────────────────────────────────────
            col_a, col_b, col_c = st.columns([2, 1, 1])

            with col_a:
                st.markdown(f"""
                <div>
                    <div class="label">Today's Top Pick</div>
                    <div class="ticker-badge">{signal['ticker']}</div>
                    <div class="dim" style="font-size:12px;">{signal['date']}</div>
                </div>
                """, unsafe_allow_html=True)

            with col_b:
                st.metric("Conviction Score", f"{score:.0f} / 100")

            with col_c:
                st.metric("ARB Risk", signal['arb_label'].split()[0])

            st.markdown("---")

            # ── FVG Zone ──────────────────────────────────────────
            st.markdown("#### 📐 FVG Zone (Imbalance)")
            c1, c2, c3 = st.columns(3)
            c1.metric("Zone Bottom", f"{signal['fvg_bottom']:,.0f}")
            c2.metric("Zone Top",    f"{signal['fvg_top']:,.0f}")
            c3.metric("Gap Size",    f"{signal['fvg_gap_pct']}%")

            st.markdown("---")

            # ── Entry / SL / TP ───────────────────────────────────
            st.markdown("#### 🎯 Trade Levels")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Entry",      f"Rp {signal['entry']:,.0f}")
            col2.metric("Stop Loss",  f"Rp {signal['sl']:,.0f}",  delta=f"-{signal['sl_pct']}%",  delta_color="inverse")
            col3.metric("Take Profit",f"Rp {signal['tp']:,.0f}",  delta=f"+{signal['tp_pct']}%")
            col4.metric("R:R Ratio",  f"1 : {signal['rr_ratio']}")

            st.markdown("---")

            # ── Position ──────────────────────────────────────────
            st.markdown("#### 💰 Position Sizing (All-In)")
            col5, col6, col7, col8 = st.columns(4)
            col5.metric("Lots",           f"{signal['lots']:,}")
            col6.metric("Shares",         f"{signal['shares']:,}")
            col7.metric("Capital In",     f"Rp {signal['capital_in']:,.0f}")
            col8.metric("Broker Fee",     f"Rp {signal['buy_fee_idr']:,.0f}")

            st.markdown("---")

            # ── Scenarios ─────────────────────────────────────────
            st.markdown("#### 📈 Expected Scenarios (after all fees)")
            s1, s2 = st.columns(2)
            with s1:
                st.markdown(f"""
                <div class="signal-box">
                    <div style="font-size:11px; color:#8b949e; margin-bottom:8px;">✅ TP HIT SCENARIO</div>
                    <div style="font-size:28px; color:#00ff88; font-weight:700;">+{signal['tp_net_pct']}%</div>
                    <div style="color:#8b949e; font-size:12px;">Net return after buy + sell fees</div>
                </div>
                """, unsafe_allow_html=True)

            with s2:
                st.markdown(f"""
                <div class="signal-box danger">
                    <div style="font-size:11px; color:#8b949e; margin-bottom:8px;">❌ SL HIT SCENARIO</div>
                    <div style="font-size:28px; color:#ff3b30; font-weight:700;">{signal['sl_net_pct']}%</div>
                    <div style="color:#8b949e; font-size:12px;">Max loss if SL triggers cleanly</div>
                </div>
                """, unsafe_allow_html=True)

            # ── Score Breakdown ───────────────────────────────────
            with st.expander("🔬 Score Breakdown"):
                bd = signal.get('breakdown', {})
                b1, b2, b3, b4 = st.columns(4)
                b1.metric("FVG Size",    f"{bd.get('fvg_size_score', 0):.1f} / 30")
                b2.metric("Volume",      f"{bd.get('volume_score', 0):.1f} / 30")
                b3.metric("Trend",       f"{bd.get('trend_score', 0):.1f} / 25")
                b4.metric("ARB Safety",  f"{bd.get('arb_safety_score', 0):.1f} / 15")
                st.markdown(f"**Vol Ratio:** {bd.get('vol_ratio', 0):.2f}x average volume")

            # ── Save button ───────────────────────────────────────
            if st.button("💾 Save Signal to Trade Log"):
                try:
                    from idx_sniper_v2 import save_signal_to_log
                    signal_to_save = {k: v for k, v in signal.items() if k != 'breakdown'}
                    signal_to_save.update({
                        'status': 'OPEN', 'exit_price': None,
                        'exit_date': None, 'actual_pnl_pct': None, 'result': None
                    })
                    save_signal_to_log(pd.DataFrame([signal_to_save]))
                    st.success("✅ Signal saved to `sniper_trade_log.csv`")
                except Exception as e:
                    st.error(f"Save failed: {e}")


# ════════════════════════════════════════════════════════════════
# PAGE 2: OPEN TRADES
# ════════════════════════════════════════════════════════════════

elif page == "📋 Open Trades":

    st.markdown("## 📋 Trade Manager")
    st.markdown('<p class="dim">View open positions and close them when TP or SL is hit.</p>', unsafe_allow_html=True)
    st.markdown("---")

    # ── Open trades table ────────────────────────────────────────
    if not os.path.exists(LOG_FILE):
        st.markdown("""
        <div class="no-signal">
            <div style="font-size: 28px; margin-bottom: 12px;">📂</div>
            <div>No trade log found. Run the scanner and save a signal first.</div>
        </div>
        """, unsafe_allow_html=True)

    else:
        df = pd.read_csv(LOG_FILE)
        open_trades = df[df['status'] == 'OPEN']

        if open_trades.empty:
            st.info("No open trades right now. Run the scanner to find a setup.")

        else:
            st.markdown(f"#### {len(open_trades)} Open Position(s)")

            # Show as clean table
            display = open_trades[['date','ticker','entry','sl','tp','sl_pct','tp_pct','rr_ratio','lots']].copy()
            display.columns = ['Date','Ticker','Entry','SL','TP','SL%','TP%','R:R','Lots']
            st.dataframe(display, use_container_width=True, hide_index=True)

            st.markdown("---")

            # ── Close trade form ──────────────────────────────────
            st.markdown("#### Close a Trade")

            open_tickers = open_trades['ticker'].tolist()

            col_a, col_b, col_c = st.columns(3)

            with col_a:
                ticker_to_close = st.selectbox("Ticker", open_tickers)

            with col_b:
                exit_price = st.number_input(
                    "Exit Price (IDR)",
                    min_value=1,
                    value=int(open_trades[open_trades['ticker'] == ticker_to_close]['entry'].iloc[0]) if open_tickers else 1000,
                    step=10
                )

            with col_c:
                result = st.selectbox("Result", ["TP_HIT", "SL_HIT", "MANUAL"])

            if st.button("✅ Close Trade", use_container_width=False):
                try:
                    close_trade(ticker_to_close, exit_price, result)

                    # Show PnL summary
                    entry_price = float(open_trades[open_trades['ticker'] == ticker_to_close]['entry'].iloc[0])
                    pnl = (exit_price - entry_price) / entry_price * 100
                    if pnl > 0:
                        st.success(f"🏆 Trade closed: {ticker_to_close} | +{pnl:.2f}% | {result}")
                    else:
                        st.warning(f"❌ Trade closed: {ticker_to_close} | {pnl:.2f}% | {result}")

                    st.rerun()

                except Exception as e:
                    st.error(f"Error closing trade: {e}")

        st.markdown("---")

        # ── Full trade history ────────────────────────────────────
        closed = df[df['status'] == 'CLOSED']
        if not closed.empty:
            st.markdown("#### Closed Trade History")
            hist_display = closed[['date','ticker','entry','exit_price','actual_pnl_pct','result','exit_date']].copy()
            hist_display.columns = ['Open Date','Ticker','Entry','Exit','PnL%','Result','Close Date']

            def color_pnl(val):
                try:
                    v = float(val)
                    color = '#00ff88' if v > 0 else '#ff3b30'
                    return f'color: {color}'
                except:
                    return ''

            styled = hist_display.style.applymap(color_pnl, subset=['PnL%'])
            st.dataframe(styled, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════
# PAGE 3: PERFORMANCE
# ════════════════════════════════════════════════════════════════

elif page == "📊 Performance":

    st.markdown("## 📊 Performance Dashboard")
    st.markdown('<p class="dim">Your compound returns vs IHSG. The only number that matters.</p>', unsafe_allow_html=True)
    st.markdown("---")

    if not os.path.exists(LOG_FILE):
        st.info("No trade history yet. Close some trades first.")

    else:
        df  = pd.read_csv(LOG_FILE)
        closed = df[df['status'] == 'CLOSED'].copy()

        if closed.empty:
            st.info("No closed trades yet.")

        else:
            closed['actual_pnl_pct'] = pd.to_numeric(closed['actual_pnl_pct'], errors='coerce').fillna(0)

            # ── Stats ─────────────────────────────────────────────
            total    = len(closed)
            wins     = (closed['actual_pnl_pct'] > 0).sum()
            win_rate = wins / total * 100
            avg_win  = closed[closed['actual_pnl_pct'] > 0]['actual_pnl_pct'].mean() if wins > 0 else 0
            avg_loss = closed[closed['actual_pnl_pct'] <= 0]['actual_pnl_pct'].mean() if (total - wins) > 0 else 0

            compound_multiplier = (1 + closed['actual_pnl_pct'] / 100).prod()
            compound_return     = (compound_multiplier - 1) * 100
            simple_return       = closed['actual_pnl_pct'].sum()
            compounding_bonus   = compound_return - simple_return

            # ── IHSG comparison ───────────────────────────────────
            ihsg_return = None
            try:
                import yfinance as yf
                start = closed['date'].min()
                end   = closed['exit_date'].max()
                ihsg  = yf.download('^JKSE', start=start, end=end, progress=False)['Close']
                if not ihsg.empty:
                    ihsg_return = float((ihsg.iloc[-1] - ihsg.iloc[0]) / ihsg.iloc[0] * 100)
            except:
                pass

            alpha = round(compound_return - ihsg_return, 2) if ihsg_return else None

            # ── Top metrics ───────────────────────────────────────
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Trades",    f"{total}  ({wins}W / {total-wins}L)")
            m2.metric("Win Rate",        f"{win_rate:.1f}%")
            m3.metric("Avg Winner",      f"+{avg_win:.2f}%")
            m4.metric("Avg Loser",       f"{avg_loss:.2f}%")

            st.markdown("---")

            # ── Return comparison ─────────────────────────────────
            r1, r2, r3 = st.columns(3)
            r1.metric("Simple Return",    f"{simple_return:+.2f}%",   help="Just adding up %")
            r2.metric("Compound Return",  f"{compound_return:+.2f}%", help="The real number — reinvesting every trade")
            r3.metric("Compounding Bonus",f"+{compounding_bonus:.2f}%", help="Free returns from compounding vs simple math")

            if ihsg_return is not None:
                i1, i2 = st.columns(2)
                i1.metric("IHSG Return (same period)", f"{ihsg_return:+.2f}%")
                i2.metric("Your Alpha",                f"{alpha:+.2f}%",
                          delta="Beating market 🏆" if alpha > 0 else "Underperforming ⚠️")

            st.markdown("---")

            # ── Capital curve ─────────────────────────────────────
            st.markdown("#### 📈 Compound Capital Curve")

            starting_cap = None
            if os.path.exists(COMPOUND_FILE):
                with open(COMPOUND_FILE) as f:
                    curve_data = json.load(f)
                starting_cap = curve_data.get('starting_capital')

            if starting_cap:
                # Rebuild the capital curve trade by trade
                capitals = [starting_cap]
                dates    = [closed['date'].iloc[0]]
                running  = starting_cap

                for _, row in closed.iterrows():
                    running = running * (1 + row['actual_pnl_pct'] / 100)
                    capitals.append(running)
                    dates.append(row.get('exit_date', row['date']))

                curve_df = pd.DataFrame({'Date': dates, 'Capital (IDR)': capitals})
                curve_df['Date'] = pd.to_datetime(curve_df['Date'])
                curve_df = curve_df.set_index('Date')

                # Plot with Streamlit's native chart
                st.line_chart(curve_df, color="#00ff88")

                final_cap = capitals[-1]
                net_gain  = final_cap - starting_cap
                col_s, col_f, col_g = st.columns(3)
                col_s.metric("Starting Capital", f"Rp {starting_cap:,.0f}")
                col_f.metric("Current Capital",  f"Rp {final_cap:,.0f}")
                col_g.metric("Net Gain",         f"Rp {net_gain:,.0f}", delta=f"{compound_return:+.2f}%")

            else:
                st.info("Run `init_compound_curve()` in your notebook to track the capital curve.")

            # ── Best / Worst trades ───────────────────────────────
            st.markdown("---")
            bw1, bw2 = st.columns(2)
            best  = closed.loc[closed['actual_pnl_pct'].idxmax()]
            worst = closed.loc[closed['actual_pnl_pct'].idxmin()]

            with bw1:
                st.markdown(f"""
                <div class="signal-box">
                    <div class="label">🏅 Best Trade</div>
                    <div style="font-size:22px; color:#00ff88; font-family: Space Mono; font-weight:700;">
                        {best['ticker']}  +{best['actual_pnl_pct']:.2f}%
                    </div>
                    <div class="dim" style="font-size:12px;">{best['date']}</div>
                </div>
                """, unsafe_allow_html=True)

            with bw2:
                st.markdown(f"""
                <div class="signal-box danger">
                    <div class="label">💀 Worst Trade</div>
                    <div style="font-size:22px; color:#ff3b30; font-family: Space Mono; font-weight:700;">
                        {worst['ticker']}  {worst['actual_pnl_pct']:.2f}%
                    </div>
                    <div class="dim" style="font-size:12px;">{worst['date']}</div>
                </div>
                """, unsafe_allow_html=True)

            # ── Download log ──────────────────────────────────────
            st.markdown("---")
            st.download_button(
                "⬇️  Download Trade Log CSV",
                data=df.to_csv(index=False),
                file_name=f"sniper_trade_log_{datetime.today().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )
