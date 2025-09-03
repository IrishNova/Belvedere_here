import pandas as pd
import numpy as np
import QuantLib as ql
from scipy.stats import norm
from scipy.interpolate import interp1d
import csv
import datetime

# ===============================
# Prediction Market Configuration
# ===============================

# Prediction market contract ranges
PREDICTION_RANGES = [
    [6100, 6199], [6200, 6299], [6300, 6399], [6400, 6499],
    [6500, 6599], [6600, 6699], [6700, 6799], [6800, 6899],
    [5900, 5999], [6000, 6099], [4800, 4899], [4900, 4999],
    [5000, 5099], [5100, 5199], [5200, 5299], [5300, 5399],
    [5400, 5499], [5500, 5599], [5600, 5699], [5700, 5799],
    [5800, 5899]
]

# Prediction market parameters
DEFAULT_TIME_TO_EXPIRY = 30 / 365  # 30 days in years
DEFAULT_REAL_WORLD_DRIFT = 0.05  # 5% annual expected return (reduced from 10%)
PREDICTION_RISK_FREE_RATE = 0.05  # 5% risk-free rate

# Prediction market price bounds
MIN_PREDICTION_PRICE = 0.01  # Minimum price (1 cent)
MAX_PREDICTION_PRICE = 0.99  # Maximum price (99 cents)

# CSV logging setup
CSV_EVENT_LOG = f"prediction_market_events_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
CSV_SUMMARY_LOG = f"prediction_market_summary_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

# Initialize CSV files
with open(CSV_EVENT_LOG, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(
        ['timestamp', 'event_type', 'underlying_key', 'underlying_price', 'strike', 'option_mid', 'iv', 'vega',
         'prediction_range', 'prediction_price', 'range_probability'])

# ===============================
# Schema
# ===============================
# Options
OptionsArray = np.dtype([
    ('bid', 'f8'),
    ('ask', 'f8'),
    ('mid', 'f8'),
    ('last', 'f8'),
    ('iv', 'f8'),
    ('vega', 'f8')
])

# Live state:
# market[underlying]['underlying']            -> OptionsArray record (bid/ask/mid/last) Should be just price
# market[underlying]['options'][strike:int]   -> OptionsArray record (bid/ask/mid/iv/vega)
# market[underlying]['prediction_markets'][range_key:str] -> prediction market price (0-100)
market = {}


# ===============================
# Prediction Market Pricing Functions
# ===============================

def options_to_prediction_price(underlying_price, strike, implied_vol, time_to_expiry, real_world_drift,
                                risk_free_rate=0.05):
    """
    Convert single options data point to prediction market price

    Parameters:
    -----------
    underlying_price : float
        Current underlying price
    strike : float
        Option strike price
    implied_vol : float
        Implied volatility (as decimal, e.g. 0.1446 for 14.46%)
    time_to_expiry : float
        Time to expiry in years
    real_world_drift : float
        Expected real-world return (as decimal, e.g. 0.10 for 10%)
    risk_free_rate : float, optional
        Risk-free rate (default 0.05)

    Returns:
    --------
    float
        Prediction market price (0-100 scale)
    """
    if implied_vol <= 0 or time_to_expiry <= 0:
        return 0.0

    try:
        # Calculate d2 using real-world drift instead of risk-free rate
        d2 = (np.log(underlying_price / strike) + (real_world_drift - 0.5 * implied_vol ** 2) * time_to_expiry) / (
                    implied_vol * np.sqrt(time_to_expiry))

        # Real-world probability of finishing above strike
        prob_above_strike = norm.cdf(d2)

        # Convert to 0-100 prediction market price
        return prob_above_strike * 100
    except (ValueError, ZeroDivisionError):
        return 0.0


def get_prediction_prices_for_chain(underlying_key, prediction_ranges, time_to_expiry=DEFAULT_TIME_TO_EXPIRY,
                                    real_world_drift=DEFAULT_REAL_WORLD_DRIFT):
    """
    Get prediction market prices for all ranges using current market data

    Parameters:
    -----------
    underlying_key : str (e.g., 'SPXW', 'NDXP')
    prediction_ranges : list of lists [[6100,6199], [6200,6299], ...]
    time_to_expiry : float (years)
    real_world_drift : float (default 0.10 for 10% annual return)

    Returns:
    --------
    dict: {range_key: {'price': prediction_price, 'probability': range_probability}}
    """
    if underlying_key not in market:
        return {}

    underlying_price = market[underlying_key]["underlying"]['last']
    if underlying_price <= 0:
        return {}

    # Extract strikes and IVs from current market data
    options_data = market[underlying_key]["options"]
    strikes = []
    ivs = []

    for strike in sorted(options_data.keys()):
        option = options_data[strike]
        if option['iv'] > 0:  # Only use options with valid IV
            strikes.append(strike)
            ivs.append(option['iv'])

    if len(strikes) < 2:
        return {}  # Need at least 2 points for interpolation

    # Create volatility interpolation function
    try:
        vol_interp = interp1d(strikes, ivs, kind='linear',
                              bounds_error=False, fill_value='extrapolate')
    except ValueError:
        return {}

    results = {}
    timestamp = datetime.datetime.now().isoformat()

    for range_bounds in prediction_ranges:
        lower_bound, upper_bound = range_bounds
        range_key = f"{lower_bound}-{upper_bound}"

        # Get interpolated volatilities for the range boundaries
        try:
            vol_lower = float(vol_interp(lower_bound))
            vol_upper = float(vol_interp(upper_bound))

            # Ensure positive volatilities
            vol_lower = max(0.01, vol_lower)  # Minimum 1% vol
            vol_upper = max(0.01, vol_upper)

            # Calculate probabilities for each boundary
            # P(S > lower_bound)
            d2_lower = (np.log(underlying_price / lower_bound) +
                        (real_world_drift - 0.5 * vol_lower ** 2) * time_to_expiry) / (
                                   vol_lower * np.sqrt(time_to_expiry))
            prob_above_lower = norm.cdf(d2_lower)

            # P(S > upper_bound)
            d2_upper = (np.log(underlying_price / upper_bound) +
                        (real_world_drift - 0.5 * vol_upper ** 2) * time_to_expiry) / (
                                   vol_upper * np.sqrt(time_to_expiry))
            prob_above_upper = norm.cdf(d2_upper)

            # P(lower_bound < S <= upper_bound) = P(S > lower) - P(S > upper)
            range_probability = max(0.0, prob_above_lower - prob_above_upper)
            prediction_price = range_probability  # Keep as probability (0.0 to 1.0)

            # Apply prediction market price bounds (0.01 to 0.99)
            prediction_price = max(MIN_PREDICTION_PRICE, min(MAX_PREDICTION_PRICE, prediction_price))

            results[range_key] = {
                'price': prediction_price,
                'probability': range_probability,
                'vol_lower': vol_lower,
                'vol_upper': vol_upper
            }

            # Log to CSV
            with open(CSV_EVENT_LOG, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([timestamp, 'prediction_reprice', underlying_key, underlying_price,
                                 f"{lower_bound}-{upper_bound}", '', '', '', range_key, prediction_price,
                                 range_probability])

        except (ValueError, ZeroDivisionError) as e:
            # Skip this range if calculation fails
            continue

    return results


def reprice_prediction_markets(underlying_key):
    """
    Reprice all prediction market contracts for a given underlying
    Called after options repricing to update prediction market prices
    """
    print(f"  -> PREDICTION REPRICE: {underlying_key}")

    if underlying_key not in market:
        return

    # Calculate prediction market prices
    prediction_prices = get_prediction_prices_for_chain(underlying_key, PREDICTION_RANGES)

    # Update market data structure
    if 'prediction_markets' not in market[underlying_key]:
        market[underlying_key]['prediction_markets'] = {}

    market[underlying_key]['prediction_markets'].update(prediction_prices)

    # Count updated contracts
    updated_count = len([p for p in prediction_prices.values() if p['price'] > 0])
    total_count = len(PREDICTION_RANGES)

    print(f"  -> PREDICTION UPDATE: {underlying_key} - Updated {updated_count}/{total_count} contracts")


# ===============================
# Parsing helpers (row-by-row)
# ===============================
def parse_ticker_parts(raw_ticker, is_underlying):
    """
    Parse IBKR-like ticker strings.
    Example option: 'SPXW 250815C06380'  (or with an extra space before 'C')
    Returns (underlying:str, strike:int|None)
    """
    if not raw_ticker or not isinstance(raw_ticker, str):
        return None, None

    parts = raw_ticker.split()
    if len(parts) == 0:
        return None, None

    underlying = parts[0]

    if is_underlying:
        return underlying, None

    # Option form can be either ['SPXW', '250815C06380'] or ['SPXW','250815','C06380']
    if len(parts) == 2:
        option_blob = parts[1]  # '250815C06380'
        if len(option_blob) < 8:  # need YYMMDD + C/P + strike
            return underlying, None
        strike_str = option_blob[7:]  # skip 6 date chars + 1 CP char
    elif len(parts) >= 3:
        cp_and_strike = parts[2]  # 'C06380'
        if len(cp_and_strike) < 2:
            return underlying, None
        strike_str = cp_and_strike[1:]  # drop the 'C'
    else:
        return underlying, None

    # normalize leading zeros, convert to int
    try:
        strike = int(strike_str.lstrip('0') or '0')
    except ValueError:
        strike = None

    return underlying, strike


def underlying_parser(bar):
    """Underlying price parser, only takes SPX
    and NDX. No options"""
    if bar['price'] and bar['price'] > 0:
        if bar['tick_type'] == 4.0:
            return bar['price']
    return False


def reprice(underlying_key):
    """
    Reprice all options in a chain when underlying price changes.
    underlying_key: str (e.g., 'SPXW', 'NDXP')
    """
    print(f"REPRICE CALLED: {underlying_key}")

    underlying_last = market[underlying_key]["underlying"]['last']

    if underlying_last <= 0:
        print(f"  -> SKIPPED: No valid underlying price ({underlying_last})")
        return

    total_options = len(market[underlying_key]["options"])
    option_count = 0
    timestamp = datetime.datetime.now().isoformat()

    for strike in market[underlying_key]["options"]:
        option_record = market[underlying_key]["options"][strike]

        if option_record['mid'] > 0:
            iv, vega = pricing_model(option_record['mid'], underlying_last, strike, underlying_key, option_record)
            option_record['iv'] = iv
            option_record['vega'] = vega
            option_count += 1

            # Log to CSV
            with open(CSV_EVENT_LOG, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([timestamp, 'option_reprice', underlying_key, underlying_last,
                                 strike, option_record['mid'], iv, vega, '', '', ''])

    print(
        f"  -> CHAIN REPRICE: {underlying_key} @ {underlying_last:.2f} - Updated {option_count}/{total_options} options")

    # Reprice prediction markets after options are updated
    reprice_prediction_markets(underlying_key)


def reprice_single_option(underlying_key, strike):
    """
    Reprice just one specific option when its bid/ask changes.
    underlying_key: str (e.g., 'SPXW', 'NDXP')
    strike: int (e.g., 6380)
    """
    print(f"REPRICE SINGLE CALLED: {underlying_key} {strike}")

    underlying_last = market[underlying_key]["underlying"]['last']

    if underlying_last <= 0:
        print(f"  -> SKIPPED: No valid underlying price ({underlying_last})")
        return

    option_record = market[underlying_key]["options"][strike]
    timestamp = datetime.datetime.now().isoformat()

    if option_record['mid'] > 0:
        iv, vega = pricing_model(option_record['mid'], underlying_last, strike, underlying_key, option_record)
        option_record['iv'] = iv
        option_record['vega'] = vega
        print(
            f"  -> OPTION REPRICE: {underlying_key} {strike} @ mid={option_record['mid']:.2f} (underlying={underlying_last:.2f})")

        # Log to CSV
        with open(CSV_EVENT_LOG, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, 'single_option_reprice', underlying_key, underlying_last,
                             strike, option_record['mid'], iv, vega, '', '', ''])
    else:
        print(f"  -> SKIPPED: No valid mid price ({option_record['mid']})")

    # Reprice prediction markets after option is updated
    reprice_prediction_markets(underlying_key)


# ===============================
# Pricing Model - The Core Engine
# ===============================

# QuantLib configuration
calendar = ql.NullCalendar()
day_counter = ql.Actual365Fixed()

# Market parameters (you can adjust these)
RISK_FREE_RATE = 0.05  # 5%
DIVIDEND_YIELD = 0.02  # 2%

# Default IV guess for new options
DEFAULT_IV_GUESS = 0.20  # 20%

# Date configuration - adjust these as needed
CURRENT_DATE = (9, 15, 2025)  # (month, day, year) - Aug 29, 2025
EXPIRY_DATE = (9, 20, 2025)  # (month, day, year) - Sep 20, 2025


def pricing_model(option_mid, underlying_last, strike, underlying_key, option_record):
    """
    The Core Pricing Engine - This is where all the magic happens.

    Everything else in the system exists to feed data to this function.
    This function takes market data and returns Greeks.

    Args:
        option_mid: Current mid price of the option
        underlying_last: Current underlying price
        strike: Strike price
        underlying_key: Underlying symbol (e.g., 'SPXW')
        option_record: The numpy record containing previous IV (for memory system)

    Returns:
        tuple: (implied_volatility, vega)
    """
    try:
        # Setup QuantLib dates
        month, day, year = CURRENT_DATE
        calculation_date = ql.Date(day, month, year)
        ql.Settings.instance().evaluationDate = calculation_date

        month, day, year = EXPIRY_DATE
        expiry_date = ql.Date(day, month, year)

        # Create the option (assuming Call for now)
        payoff = ql.PlainVanillaPayoff(ql.Option.Call, strike)
        exercise = ql.EuropeanExercise(expiry_date)
        option = ql.VanillaOption(payoff, exercise)

        # Market data handles
        spot_handle = ql.QuoteHandle(ql.SimpleQuote(underlying_last))
        rate_handle = ql.YieldTermStructureHandle(
            ql.FlatForward(calculation_date, RISK_FREE_RATE, day_counter)
        )
        dividend_handle = ql.YieldTermStructureHandle(
            ql.FlatForward(calculation_date, DIVIDEND_YIELD, day_counter)
        )

        # IV MEMORY SYSTEM: Use previous calculation as starting point
        if option_record['iv'] > 0:
            initial_guess = float(option_record['iv'])
            print(f"    Memory: using previous IV {initial_guess:.4f} for strike {strike}")
        else:
            initial_guess = DEFAULT_IV_GUESS
            print(f"    New option: using default IV {initial_guess:.4f} for strike {strike}")

        # Create volatility surface for IV calculation
        vol_handle = ql.BlackVolTermStructureHandle(
            ql.BlackConstantVol(calculation_date, calendar, initial_guess, day_counter)
        )

        # Black-Scholes process
        bs_process = ql.BlackScholesMertonProcess(
            spot_handle, dividend_handle, rate_handle, vol_handle
        )

        # Calculate implied volatility
        implied_vol = option.impliedVolatility(
            option_mid,  # target price
            bs_process,  # process
            1e-6,  # accuracy
            1000,  # max iterations
            0.01,  # min volatility (1%)
            2.0  # max volatility (200%)
        )

        # Calculate vega at the calculated IV
        vol_handle_vega = ql.BlackVolTermStructureHandle(
            ql.BlackConstantVol(calculation_date, calendar, implied_vol, day_counter)
        )

        bs_process_vega = ql.BlackScholesMertonProcess(
            spot_handle, dividend_handle, rate_handle, vol_handle_vega
        )

        # Set engine and calculate vega
        engine = ql.AnalyticEuropeanEngine(bs_process_vega)
        option.setPricingEngine(engine)
        vega = option.vega()

        print(f"    Result: IV={implied_vol:.4f} ({implied_vol * 100:.2f}%), Vega={vega:.3f}")

        return implied_vol, vega

    except Exception as e:
        print(f"    PRICING ERROR for {underlying_key} {strike}: {e}")
        # Fallback: return previous values or zeros
        if option_record['iv'] > 0:
            return float(option_record['iv']), float(option_record['vega'])
        else:
            return 0.0, 0.0


# ===============================
# Setup from your `test` hashmap
# ===============================
def setup_from_strike_map(strike_map):
    """
    strike_map: { underlying:str -> [strike:int, ...] }
    Initializes market with an underlying record and per-strike option records.
    """
    for und, strikes in strike_map.items():
        if und not in market:
            market[und] = {
                "underlying": np.zeros(1, dtype=OptionsArray)[0],
                "options": {},
                "prediction_markets": {}  # Initialize prediction markets dictionary
            }
        # ensure unique, keep as ints
        for k in sorted(set(int(s) for s in strikes if s is not None)):
            if k not in market[und]["options"]:
                market[und]["options"][k] = np.zeros(1, dtype=OptionsArray)[0]


# ===============================
# Event handler (bar-by-bar)
# ===============================
def detail_parse(bar):
    """
    bar keys (raw parquet row after JSON-compat tweaks):
      - open_interest_ticker  (str|None) -> underlying quote rows
      - option_ticker         (str|None) -> option quote rows
      - tick_type             (1.0=bid, 2.0=ask)
      - price                 (float)
    """
    n1 = bar.get('open_interest_ticker')
    n2 = bar.get('option_ticker')
    tt = bar.get('tick_type')
    price = bar.get('price')

    if bar['underlying'] == "SPX":
        price = underlying_parser(bar)
        if price:
            # Convert SPX -> SPXW for market object key
            underlying_key = "SPXW"
            if underlying_key not in market:
                market[underlying_key] = {
                    "underlying": np.zeros(1, dtype=OptionsArray)[0],
                    "options": {},
                    "prediction_markets": {}
                }
            # Update the underlying record with last price
            market[underlying_key]["underlying"]['last'] = price
            reprice(underlying_key)
            return underlying_key, price

    if bar['underlying'] == "NDX":
        price = underlying_parser(bar)
        if price:
            # Convert NDX -> NDXP for market object key
            underlying_key = "NDXP"
            if underlying_key not in market:
                market[underlying_key] = {
                    "underlying": np.zeros(1, dtype=OptionsArray)[0],
                    "options": {},
                    "prediction_markets": {}
                }
            # Update the underlying record with last price
            market[underlying_key]["underlying"]['last'] = price
            reprice(underlying_key)
            return underlying_key, price

    # Guard
    if price is None or tt not in (1.0, 2.0):
        return

    # Underlying update - skip for indexes since they only have last prices
    if n1 is not None:
        return

    # Option update
    if n2 is not None:
        underlying, strike = parse_ticker_parts(n2, is_underlying=False)
        if underlying is None or strike is None:
            return
        if underlying not in market:
            market[underlying] = {
                "underlying": np.zeros(1, dtype=OptionsArray)[0],
                "options": {},
                "prediction_markets": {}
            }
        if strike not in market[underlying]["options"]:
            # If not pre-initialized by test map, create it defensively
            market[underlying]["options"][strike] = np.zeros(1, dtype=OptionsArray)[0]

        rec = market[underlying]["options"][strike]
        if tt == 1.0:
            rec['bid'] = price
        elif tt == 2.0:
            rec['ask'] = price
        if rec['bid'] > 0 and rec['ask'] > 0:
            rec['mid'] = (rec['bid'] + rec['ask']) / 2.0
            reprice_single_option(underlying, strike)


# ===============================
# Simulation driver (bar-by-bar)
# ===============================
def simulate_ib_data_from_parquet(df):
    """
    Feed rows as IB-like events into detail_parse().
    """
    for i in range(len(df)):
        row_dict = df.iloc[i].to_dict()

        # Make JSON-serializable (mirrors your current approach)
        for key, value in list(row_dict.items()):
            try:
                if hasattr(value, 'tolist'):
                    row_dict[key] = value.tolist()
                elif pd.isna(value):
                    row_dict[key] = None
                elif hasattr(value, 'isoformat'):
                    row_dict[key] = value.isoformat()
                elif isinstance(value, pd.Timestamp):
                    row_dict[key] = str(value)
            except (ValueError, TypeError):
                row_dict[key] = str(value) if value is not None else None

        # Now process bar as if it came from IB
        detail_parse(row_dict)


# ===============================
# Enhanced Pretty Print & CSV Export
# ===============================
def print_market_summary():
    """Enhanced market summary with prediction markets"""
    print("\n=== Market Summary ===")
    for und, data in market.items():
        u = data["underlying"]
        print(f"{und} (Underlying): last={u['last']:.2f}")

        # Print options data
        print("  Options:")
        for strike in sorted(data["options"].keys()):
            o = data["options"][strike]
            print(
                f"    Strike {strike}: bid={o['bid']:.2f}, ask={o['ask']:.2f}, mid={o['mid']:.2f}, iv={o['iv']:.4f}, vega={o['vega']:.4f}")

        # Print prediction market data
        if 'prediction_markets' in data and data['prediction_markets']:
            print("  Prediction Markets:")
            for range_key in sorted(data['prediction_markets'].keys()):
                pm = data['prediction_markets'][range_key]
                print(f"    Range {range_key}: price={pm['price']:.2f}, prob={pm['probability']:.4f}")
        else:
            print("  Prediction Markets: No data available")


def export_summary_to_csv():
    """Export final market state to CSV for analysis"""
    summary_data = []

    for underlying_key, data in market.items():
        underlying_price = data["underlying"]['last']

        # Export options data
        for strike in sorted(data["options"].keys()):
            option = data["options"][strike]
            summary_data.append({
                'type': 'option',
                'underlying': underlying_key,
                'underlying_price': underlying_price,
                'strike_or_range': strike,
                'bid': option['bid'],
                'ask': option['ask'],
                'mid': option['mid'],
                'last': option['last'],
                'iv': option['iv'],
                'vega': option['vega'],
                'prediction_price': '',
                'probability': ''
            })

        # Export prediction market data
        if 'prediction_markets' in data:
            for range_key, pm_data in data['prediction_markets'].items():
                summary_data.append({
                    'type': 'prediction_market',
                    'underlying': underlying_key,
                    'underlying_price': underlying_price,
                    'strike_or_range': range_key,
                    'bid': '',
                    'ask': '',
                    'mid': '',
                    'last': '',
                    'iv': '',
                    'vega': '',
                    'prediction_price': pm_data['price'],
                    'probability': pm_data['probability']
                })

    # Write to CSV
    if summary_data:
        df_summary = pd.DataFrame(summary_data)
        df_summary.to_csv(CSV_SUMMARY_LOG, index=False)
        print(f"\nSummary exported to: {CSV_SUMMARY_LOG}")
        print(f"Event log available at: {CSV_EVENT_LOG}")


# ===============================
# Main
# ===============================
if __name__ == "__main__":
    print(f"Starting Options & Prediction Market Pricing Engine")
    print(f"Event log: {CSV_EVENT_LOG}")
    print(f"Summary log: {CSV_SUMMARY_LOG}")
    print(f"Prediction market ranges: {len(PREDICTION_RANGES)} contracts")

    # 1) Load a slice for sim
    df = pd.read_parquet('market_data.parquet').head(500)

    # 2) Build your test hashmap {UNDERLYING: [strike, ...]}
    #    (exactly what you already implemented)
    tickers = set()
    for t in df['open_interest_ticker'].dropna():
        tickers.add(t)
    for t in df['option_ticker'].dropna():
        tickers.add(t)


    def quick_parser(t):
        # mirror your simple parser (handles either '...C06380' or 'C06380' split form)
        parts = str(t).split()
        und = parts[0]
        if len(parts) >= 3:
            # 'C06380' in parts[2]
            s = parts[2][1:] if parts[2][0] in ('C', 'P') else parts[2]
        elif len(parts) == 2:
            # '250815C06380' in parts[1]
            s = parts[1][7:] if len(parts[1]) >= 8 else ''
        else:
            s = ''
        try:
            strike = int(s.lstrip('0') or '0')
        except ValueError:
            strike = None
        return und, strike


    test = {}
    for t in tickers:
        und, s = quick_parser(t)
        if und not in test:
            test[und] = []
        if s is not None:
            test[und].append(s)

    # 3) Initialize market from your test hashmap
    setup_from_strike_map(test)

    # 4) Run the bar-by-bar simulation
    simulate_ib_data_from_parquet(df)

    # 5) Inspect and export
    print_market_summary()
    export_summary_to_csv()

    print(f"\n=== Processing Complete ===")
    print(f"Check {CSV_EVENT_LOG} for detailed event-by-event data")
    print(f"Check {CSV_SUMMARY_LOG} for final market snapshot")
