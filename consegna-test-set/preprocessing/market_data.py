from dataclasses import dataclass

import pandas as pd

from preprocessing.options import filter_option_quotes, filter_smile_quotes


@dataclass
class MarketData:
    calibration_quotes: pd.DataFrame
    trading_quotes: pd.DataFrame
    marking_quotes: pd.DataFrame
    spot: pd.DataFrame


def load_market_data(config, *, through=None):
    """Load options and futures from the paths in the replay configuration.

    The optional cutoff limits both sources to information available through
    that date. Returns a MarketData object with separate quote tables for
    calibration, trading and marking, and consolidated futures settlements.
    """
    quotes = pd.read_parquet(
        config.parquet,
        columns=["date", "option_ticker", "expiration", "actual_underlying_ticker", "strike", "option_type",
                 "settlement_price", "underlying_settlement", "time_to_expiry_days",
                 "option_bid", "option_ask", "underlying_bid", "underlying_ask"],
    )
    quotes["date"] = pd.to_datetime(quotes["date"])
    quotes["expiration"] = pd.to_datetime(quotes["expiration"])
    if through is not None:
        quotes = quotes.loc[quotes.date.isna() | quotes.date.le(through)].copy()
    keys = quotes[["date", "option_ticker"]]
    if keys.isna().any().any() or keys.duplicated().any():
        raise ValueError(f"{config.parquet}: missing or duplicate date/option_ticker")

    spot = load_futures(config.excel, quotes, config.contracts, through=through)
    spot = settlement_for(spot)
    spot = spot.set_index(["date", "future_ticker"])

    trading_quotes = filter_option_quotes(quotes)
    calibration_quotes = filter_smile_quotes(trading_quotes)
    # Trading requires valid contract metadata, but not an invertible settlement.
    valid_contract = (trading_quotes.expiration.notna()
                      & trading_quotes.actual_underlying_ticker.notna()
                      & trading_quotes.option_type.isin(["Call", "Put"])
                      & (trading_quotes.strike > 0) & (trading_quotes.strike < float("inf")))
    trading_quotes = trading_quotes.loc[valid_contract].copy()
    return MarketData(calibration_quotes, trading_quotes, quotes.copy(), spot)


def load_futures(excel, quotes, contracts, *, through=None):
    """Merge front futures quotes from Excel with second futures quotes from the option table.

    Inputs are the workbook path, the option quotes, the two contract codes
    and an optional cutoff. Returns dated settlement, bid and ask rows.
    Conflicting daily values are checked during consolidation.
    """
    april, may = contracts
    columns = ["date", "future_ticker", "settlement", "bid", "ask"]

    april_spot = pd.read_excel(
        excel,
        sheet_name=april, usecols=["date", "settlement", "bid", "ask"],
        parse_dates=["date"],
    ).assign(future_ticker=april)

    if through is not None:
        april_spot = april_spot.loc[april_spot.date.isna() | april_spot.date.le(through)]
    if april_spot.date.isna().any() or april_spot.date.duplicated().any():
        raise ValueError(f"{excel}: missing or duplicate date in {april}")

    may_spot = quotes.loc[quotes["actual_underlying_ticker"] == may].rename(
        columns={
            "actual_underlying_ticker": "future_ticker",
            "underlying_settlement": "settlement",
            "underlying_bid": "bid",
            "underlying_ask": "ask",
        }
    )

    spot = pd.concat([april_spot[columns], may_spot[columns]], ignore_index=True)
    return spot.drop_duplicates().sort_values(["date", "future_ticker"], ignore_index=True)


def settlement_for(spot):
    """
    INPUT:
        spot = futures quotes, possibly with several rows for the same day.

    OUTPUT:
        clean_spot = one row per date and ticker, with one settlement price.
        Bid and ask are kept only if their available values agree.
    """
    rows = []
    for (date, ticker), quotes in spot.groupby(["date", "future_ticker"]):
        settlements = quotes["settlement"].dropna().unique()
        if len(settlements) != 1:
            raise ValueError(f"Missing or conflicting settlement for {ticker} on {date}")

        bids = quotes["bid"].dropna().unique()
        asks = quotes["ask"].dropna().unique()
        bid = bids[0] if len(bids) == 1 else float("nan")
        ask = asks[0] if len(asks) == 1 else float("nan")
        rows.append([date, ticker, settlements[0], bid, ask])

    clean_spot = pd.DataFrame(rows, columns=["date", "future_ticker", "settlement", "bid", "ask"])
    return clean_spot
