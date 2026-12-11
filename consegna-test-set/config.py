from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
OPTION_STRIKE_BAND = 0.10
OPTION_MIN_DAYS = 5  # Calendar days, for both opening and retaining an option.
TRAIN_QUOTES = "unpivoted_bid_offer_train_clean.parquet"
WORKBOOK = "COJ21_COZ22_historical_series.xlsx"
DATA_DIR = ROOT if (ROOT / WORKBOOK).is_file() and (ROOT / TRAIN_QUOTES).is_file() else ROOT.parent


@dataclass(frozen=True)
class Config:
    emission_date: pd.Timestamp
    averaging_month: str
    contracts: tuple[str, str]
    front_expiry: pd.Timestamp
    parquet: Path | None
    sofr: Path | None
    excel: Path = DATA_DIR / WORKBOOK
    call_strike: float = 78.
    notional: int = 1_000_000
    lot_size: int = 1_000

    def with_data_dir(self, directory):
        directory = Path(directory)
        return replace(self, excel=directory / self.excel.name,
                       parquet=directory / self.parquet.name if self.parquet else None)


TRAIN = Config(pd.Timestamp("2020-01-06"), "2021-02", ("COJ21", "COK21"),
               pd.Timestamp("2021-02-26"), DATA_DIR / TRAIN_QUOTES, ROOT / "data/SOFR.csv")
TEST = Config(pd.Timestamp("2021-04-06"), "2022-10", ("COZ22", "COF23"),
              pd.Timestamp("2022-10-31"), None, None)


def add_data_args(parser):
    parser.add_argument("--config", choices=("train", "test"), default="train")
    parser.add_argument("--data-dir", type=Path, help="Directory for default market files")
    for name in ("parquet", "excel", "sofr"):
        parser.add_argument("--" + name, type=Path)


def selected_config(args):
    config = TRAIN if args.config == "train" else TEST
    if args.data_dir:
        config = config.with_data_dir(args.data_dir)
    overrides = {name: getattr(args, name) for name in ("excel", "parquet", "sofr")
                 if getattr(args, name) is not None}
    return replace(config, **overrides)
