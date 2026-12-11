import pandas as pd
from pandas.tseries.holiday import GoodFriday, USFederalHolidayCalendar


def prepare_sofr(csv_path, dates):
    """Align published SOFR rates and realized cash accrual to replay dates.

    Inputs: a CSV of observation dates and SOFR in percent, and the dates
    at which the replay values the portfolio. Returns a date-indexed table
    with the last published rate in decimal units and the cash growth factor
    since the previous replay date.
    """
    dates = pd.DatetimeIndex(dates)
    data = pd.read_csv(csv_path, parse_dates=["observation_date"], na_values=".")
    if data.observation_date.isna().any() or data.observation_date.duplicated().any():
        raise ValueError(f"{csv_path}: missing or duplicate SOFR date")
    if data.SOFR.abs().eq(float("inf")).any():
        raise ValueError(f"{csv_path}: non-finite SOFR rate")
    fixings = data.set_index("observation_date")["SOFR"].dropna().sort_index() / 100
    if fixings.empty or fixings.index[0] >= dates[0]:
        raise ValueError("Servono i fixing SOFR dal giorno precedente fino a fine backtest.")

    # SOFR publication days in the lab periods (FRED SOFR, NY Fed).
    start = dates[0] - pd.Timedelta(days=10)
    end = dates[-1]
    holidays = USFederalHolidayCalendar().holidays(start, end).union(GoodFriday.dates(start, end))
    holidays = holidays.difference(pd.to_datetime(["2021-06-18", "2021-12-31"]))
    sessions = pd.bdate_range(start, end).difference(holidays)
    previous = sessions[sessions < dates[0]][-1]
    required = sessions[(sessions >= previous) & (sessions < end)]
    missing = required.difference(fixings.index)
    if len(missing):
        raise ValueError(f"{csv_path}: missing SOFR observation on {missing[0].date()}")

    # A fixing becomes public on the following SOFR business day.
    # The observation for the last valuation date is published afterwards.
    # An empty slot at that date can timestamp publication of the previous rate.
    published = fixings.reindex(fixings.index.union([end])) if end in sessions else fixings
    published = published.shift(1)
    known_rate = published.reindex(dates, method="ffill")
    if known_rate.isna().any():
        raise ValueError("Manca un fixing SOFR già pubblicato alla prima valutazione.")

    # Accrue cash on ACT/360; Friday's fixing also applies to the weekend.
    # An accrual endpoint does not require the fixing observed at that endpoint.
    if end > fixings.index[-1]:
        fixings = fixings.reindex(fixings.index.union([end]))
    days = fixings.index.to_series().diff().dt.days
    growth = 1 + fixings.shift(1) * days / 360
    growth.iloc[0] = 1.0
    if not growth.loc[:end].map(lambda x: x > 0 and x < float("inf")).all():
        raise ValueError(f"{csv_path}: invalid SOFR cash growth")
    cash_index = growth.cumprod()
    # Apply simple interest between fixings, including intervening Brent sessions.
    calendar = cash_index.index.union(dates)
    cash_index = cash_index.reindex(calendar).interpolate(method="time").loc[dates]
    cash_growth = cash_index / cash_index.shift(1)
    cash_growth.iloc[0] = 1.0
    return pd.DataFrame({"known_rate": known_rate, "cash_growth": cash_growth})


def discount_factor(today, payment_date, annual_rate):
    """Discount to today at a flat annual rate with daily ACT/360 compounding."""
    remaining_days = (payment_date - today).days
    return (1 + annual_rate / 360) ** (-remaining_days)
