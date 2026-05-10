from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pandas.tseries.offsets import BDay, MonthEnd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume", "OpenInt"]
LOOKBACKS = [1, 2, 3, 5, 10, 20]
ROLL_WINDOWS = [5, 10, 20]
MAX_ABS_FEATURE_VALUE = 50.0
MAX_ABS_TARGET_LOG_RETURN = 1.0
PROGRESS_EVERY_SYMBOLS = 250

PROGRESS_DRAW_DELTA = 0.02
PROGRESS_MIN_INTERVAL_SEC = 0.08


class ProgressPrinter:
    def __init__(self, stream) -> None:
        self.stream = stream
        self.interactive = bool(getattr(stream, "isatty", lambda: False)())
        self._active_line = False
        self._last_line_length = 0
        self._epoch = -1
        self._last_draw_progress = -1.0
        self._last_draw_time = 0.0
        self._last_checkpoint = -1

    @staticmethod
    def _format_loss(loss_value: float) -> str:
        if math.isnan(loss_value):
            return "nan"
        return f"{loss_value:.6f}"

    @staticmethod
    def _build_bar(progress: float, width: int = 30) -> str:
        filled = int(width * progress)
        return "#" * filled + "-" * (width - filled)

    def log(self, message: str) -> None:
        if self._active_line:
            self.stream.write("\n")
            self._active_line = False
            self._last_line_length = 0
        self.stream.write(message + "\n")
        self.stream.flush()

    def start_epoch(self, epoch: int, epochs: int) -> None:
        self._epoch = epoch
        self._last_draw_progress = -1.0
        self._last_draw_time = 0.0
        self._last_checkpoint = -1
        self.update_epoch(epoch, epochs, 0.0, float("nan"))

    def update_epoch(self, epoch: int, epochs: int, progress: float, loss_value: float) -> None:
        progress = max(0.0, min(1.0, progress))

        if self.interactive:
            now = time.monotonic()
            should_draw = (
                epoch != self._epoch
                or progress >= 1.0
                or self._last_draw_progress < 0.0
                or (progress - self._last_draw_progress) >= PROGRESS_DRAW_DELTA
                or (now - self._last_draw_time) >= PROGRESS_MIN_INTERVAL_SEC
            )
            if not should_draw:
                return

            message = (
                f"Epoch {epoch:02d}/{epochs:02d} "
                f"[{self._build_bar(progress)}] {progress * 100:6.2f}% "
                f"loss={self._format_loss(loss_value)}"
            )
            pad = max(0, self._last_line_length - len(message))
            self.stream.write("\r" + message + (" " * pad))
            self.stream.flush()

            self._active_line = True
            self._last_line_length = len(message)
            self._last_draw_progress = progress
            self._last_draw_time = now
            self._epoch = epoch
            return

        checkpoint = int(progress * 20)
        should_print = (
            epoch != self._epoch
            or progress >= 1.0
            or self._last_checkpoint < 0
            or checkpoint > self._last_checkpoint
        )
        if should_print:
            self.stream.write(
                f"Epoch {epoch:02d}/{epochs:02d} "
                f"{progress * 100:6.2f}% "
                f"loss={self._format_loss(loss_value)}\n"
            )
            self.stream.flush()
            self._last_checkpoint = checkpoint
            self._last_draw_progress = progress
            self._epoch = epoch

    def finish_epoch(self, epoch: int, epochs: int, elapsed_seconds: float) -> None:
        if self._active_line:
            self.stream.write("\n")
            self.stream.flush()
            self._active_line = False
            self._last_line_length = 0
        self.log(f"Epoch {epoch:02d}/{epochs:02d} finished in {elapsed_seconds:.2f} seconds")


LOGGER = ProgressPrinter(sys.stdout)


def live_log(message: str) -> None:
    LOGGER.log(message)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device() -> torch.device:
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def clip_numeric_array(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    X = np.nan_to_num(
        X,
        nan=0.0,
        posinf=MAX_ABS_FEATURE_VALUE,
        neginf=-MAX_ABS_FEATURE_VALUE,
    )
    return np.clip(X, -MAX_ABS_FEATURE_VALUE, MAX_ABS_FEATURE_VALUE)


def configure_runtime_warnings() -> None:
    np.seterr(over="ignore", divide="ignore", invalid="ignore")
    warnings.filterwarnings(
        "ignore",
        category=RuntimeWarning,
        message=r".*(overflow encountered in matmul|divide by zero encountered in matmul|invalid value encountered in matmul).*",
    )
    warnings.filterwarnings("ignore", category=ConvergenceWarning)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Forecast next-period stock close using an LSTM-based RNN for daily, weekly, and monthly data. "
            "Each .txt file is treated as one symbol/company."
        )
    )
    parser.add_argument("--input_dir", type=str, required=True, help="Folder containing .txt stock files.")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="forecast_output",
        help="Folder where models, metrics, and forecast CSV files are saved.",
    )
    parser.add_argument(
        "--test_size",
        type=float,
        default=0.2,
        help="Fraction of each symbol series reserved for testing when possible.",
    )
    parser.add_argument("--random_state", type=int, default=42, help="Random seed.")
    parser.add_argument("--max_iter", type=int, default=10, help="Number of training epochs.")
    parser.add_argument(
        "--max_files",
        type=int,
        default=0,
        help="Optional cap on number of input files to load. 0 means all files.",
    )
    parser.add_argument(
        "--max_train_rows",
        type=int,
        default=30000,
        help="Maximum number of training sequences to keep per frequency. 0 means keep all.",
    )
    parser.add_argument(
        "--max_test_rows",
        type=int,
        default=50000,
        help="Maximum number of test sequences to keep per frequency for evaluation. 0 means keep all.",
    )
    parser.add_argument(
        "--sequence_length",
        type=int,
        default=20,
        help="Number of past timesteps in each sequence window.",
    )
    parser.add_argument(
        "--hidden_size",
        type=int,
        default=64,
        help="LSTM hidden size.",
    )
    parser.add_argument(
        "--num_layers",
        type=int,
        default=2,
        help="Number of stacked LSTM layers.",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.2,
        help="Dropout rate used in the LSTM head.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=3e-4,
        help="Optimizer learning rate.",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-4,
        help="Optimizer weight decay.",
    )
    parser.add_argument(
        "--grad_clip",
        type=float,
        default=1.0,
        help="Gradient clipping value. Use 0 to disable.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
        help="Mini-batch size used for training and inference.",
    )
    parser.add_argument(
        "--skip_log_limit",
        type=int,
        default=0,
        help="Maximum number of skip messages to print. Use 0 to suppress skip logs.",
    )
    return parser.parse_args()


def infer_symbol(path: Path) -> str:
    stem = path.stem
    if "." in stem:
        return stem.rsplit(".", 1)[0].upper()
    return stem.upper()


def _try_read_csv(path: Path, sep: str | None) -> pd.DataFrame:
    kwargs = {
        "engine": "python",
        "on_bad_lines": "skip",
    }
    kwargs["sep"] = sep if sep is not None else None
    return pd.read_csv(path, **kwargs)


def load_stock_file(path: Path) -> pd.DataFrame:
    read_attempts: List[Tuple[str, str | None]] = [("comma", ","), ("tab", "\t"), ("auto", None)]

    last_error: Exception | None = None
    df: pd.DataFrame | None = None

    for _, sep in read_attempts:
        try:
            candidate = _try_read_csv(path, sep)
            if all(col in candidate.columns for col in REQUIRED_COLUMNS):
                df = candidate
                break
        except Exception as exc:
            last_error = exc

    if df is None:
        if last_error is not None:
            raise ValueError(f"unable to read expected columns ({last_error})")
        raise ValueError("missing required columns")

    df = df[REQUIRED_COLUMNS].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    numeric_cols = [c for c in REQUIRED_COLUMNS if c != "Date"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Date", "Open", "High", "Low", "Close", "Volume"])
    df = df[(df["Open"] > 0) & (df["High"] > 0) & (df["Low"] > 0) & (df["Close"] > 0)]
    df = df.sort_values("Date").drop_duplicates(subset="Date").reset_index(drop=True)
    df["Symbol"] = infer_symbol(path)
    return df


def load_all_files(
    input_dir: Path,
    max_files: int,
    skip_log_limit: int,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    files = sorted(list(input_dir.glob("*.txt")) + list(input_dir.glob("*.TXT")))
    if max_files > 0:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"No .txt files found in {input_dir}")

    data: Dict[str, pd.DataFrame] = {}
    skipped_records: List[Dict[str, str]] = []
    printed = 0

    live_log(f"Loading stock files from {input_dir} ...")

    for idx, path in enumerate(files, start=1):
        try:
            df = load_stock_file(path)
            if df.empty:
                reason = "no usable rows after cleaning"
                skipped_records.append({"file": path.name, "reason": reason})
                if skip_log_limit > 0 and printed < skip_log_limit:
                    live_log(f"Skipping {path.name}: {reason}")
                    printed += 1
                continue
            data[df["Symbol"].iloc[0]] = df
        except Exception as exc:
            reason = str(exc)
            skipped_records.append({"file": path.name, "reason": reason})
            if skip_log_limit > 0 and printed < skip_log_limit:
                live_log(f"Skipping {path.name}: {reason}")
                printed += 1

        if idx % 1000 == 0 or idx == len(files):
            live_log(f"Loaded file scan progress: {idx}/{len(files)}")

    if skip_log_limit > 0 and printed >= skip_log_limit and len(skipped_records) > skip_log_limit:
        live_log(f"... plus {len(skipped_records) - skip_log_limit} more skipped files during loading")

    if not data:
        raise RuntimeError("No valid stock files were loaded.")

    return data, pd.DataFrame(skipped_records)


def resample_ohlcv(df: pd.DataFrame, frequency: str) -> pd.DataFrame:
    if frequency == "daily":
        return df.copy().reset_index(drop=True)

    frame = df.copy().set_index("Date")
    agg_map = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
        "OpenInt": "last",
        "Symbol": "last",
    }

    if frequency == "weekly":
        out = frame.resample("W-FRI").agg(agg_map)
    elif frequency == "monthly":
        out = frame.resample("ME").agg(agg_map)
    else:
        raise ValueError(f"Unsupported frequency: {frequency}")

    return out.dropna(subset=["Open", "High", "Low", "Close"]).reset_index()


def add_calendar_features(df: pd.DataFrame, frequency: str) -> pd.DataFrame:
    out = df.copy()
    out["Year"] = out["Date"].dt.year.astype(int)
    out["Month"] = out["Date"].dt.month.astype(int)
    out["Quarter"] = out["Date"].dt.quarter.astype(int)
    out["WeekOfYear"] = out["Date"].dt.isocalendar().week.astype(int)
    out["DayOfWeek"] = out["Date"].dt.dayofweek.astype(int)
    out["IsMonthEnd"] = out["Date"].dt.is_month_end.astype(int)
    out["IsQuarterEnd"] = out["Date"].dt.is_quarter_end.astype(int)
    out["FrequencyCode"] = {"daily": 0, "weekly": 1, "monthly": 2}[frequency]
    return out


def _clip_series(s: pd.Series, lower: float, upper: float) -> pd.Series:
    return s.clip(lower=lower, upper=upper)


def feature_columns() -> List[str]:
    cols = [
        "Year",
        "Month",
        "Quarter",
        "WeekOfYear",
        "DayOfWeek",
        "IsMonthEnd",
        "IsQuarterEnd",
        "FrequencyCode",
        "LogClose",
        "LogVolume",
        "IntradayReturn",
        "HighCloseSpread",
        "LowCloseSpread",
        "LogReturn_1",
        "LogVolumeChange_1",
    ]
    for lb in LOOKBACKS:
        cols.extend([f"LogReturn_{lb}", f"LogVolumeChange_{lb}", f"LogCloseLag_{lb}", f"LogVolumeLag_{lb}"])
    for win in ROLL_WINDOWS:
        cols.extend([f"CloseToSMA_{win}", f"ReturnSTD_{win}", f"VolumeMean_{win}", f"VolumeSTD_{win}"])
    return cols


def build_features(df: pd.DataFrame, frequency: str, include_target: bool) -> pd.DataFrame:
    out = add_calendar_features(df, frequency)

    close = out["Close"]
    open_ = out["Open"]
    high = out["High"]
    low = out["Low"]
    volume = out["Volume"].clip(lower=0)
    log_close = np.log(close)
    log_volume = np.log1p(volume)

    out["LogClose"] = log_close
    out["LogVolume"] = log_volume
    out["IntradayReturn"] = _clip_series((close / open_) - 1.0, -2.0, 2.0)
    out["HighCloseSpread"] = _clip_series((high / close) - 1.0, -2.0, 2.0)
    out["LowCloseSpread"] = _clip_series((low / close) - 1.0, -2.0, 2.0)
    out["LogReturn_1"] = _clip_series(log_close.diff(1), -2.0, 2.0)
    out["LogVolumeChange_1"] = _clip_series(log_volume.diff(1), -5.0, 5.0)

    for lb in LOOKBACKS:
        out[f"LogReturn_{lb}"] = _clip_series(log_close.diff(lb), -2.0, 2.0)
        out[f"LogVolumeChange_{lb}"] = _clip_series(log_volume.diff(lb), -5.0, 5.0)
        out[f"LogCloseLag_{lb}"] = log_close.shift(lb)
        out[f"LogVolumeLag_{lb}"] = log_volume.shift(lb)

    for win in ROLL_WINDOWS:
        sma = close.rolling(win).mean()
        ret_std = out["LogReturn_1"].rolling(win).std(ddof=0)
        out[f"CloseToSMA_{win}"] = _clip_series((close / sma) - 1.0, -2.0, 2.0)
        out[f"ReturnSTD_{win}"] = _clip_series(ret_std, 0.0, 5.0)
        out[f"VolumeMean_{win}"] = log_volume.rolling(win).mean()
        out[f"VolumeSTD_{win}"] = _clip_series(log_volume.rolling(win).std(ddof=0), 0.0, 10.0)

    if include_target:
        out["TargetLogReturn"] = _clip_series(
            np.log(out["Close"].shift(-1) / out["Close"]),
            -MAX_ABS_TARGET_LOG_RETURN,
            MAX_ABS_TARGET_LOG_RETURN,
        )
        out["NextClose"] = out["Close"].shift(-1)
        out["ForecastDate"] = out["Date"].shift(-1)

    out = out.replace([np.inf, -np.inf], np.nan)

    if include_target:
        out = out.dropna(subset=["Date", "Close", "TargetLogReturn", "NextClose", "ForecastDate"]).reset_index(drop=True)
    else:
        out = out.dropna(subset=["Date", "Close"]).reset_index(drop=True)

    return out


def next_period_date(last_date: pd.Timestamp, frequency: str) -> pd.Timestamp:
    if frequency == "daily":
        return last_date + BDay(1)
    if frequency == "weekly":
        days_to_friday = (4 - last_date.weekday()) % 7
        return last_date + pd.Timedelta(days=7 if days_to_friday == 0 else days_to_friday)
    if frequency == "monthly":
        return last_date + MonthEnd(1)
    raise ValueError(f"Unsupported frequency: {frequency}")


def time_split_point(n_rows: int, test_size: float) -> int:
    if n_rows <= 1:
        return n_rows
    n_test = max(1, int(round(n_rows * test_size)))
    n_test = min(n_test, n_rows - 1)
    return n_rows - n_test


def build_preprocessor() -> Pipeline:
    clipper = FunctionTransformer(
        clip_numeric_array,
        validate=False,
    )

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("clipper_before_scale", clipper),
            ("scaler", RobustScaler(quantile_range=(5.0, 95.0))),
            ("clipper_after_scale", clipper),
        ]
    )


def allocate_sample_counts(counts: Dict[str, int], max_keep: int) -> Dict[str, int]:
    positive = {k: int(v) for k, v in counts.items() if int(v) > 0}
    total = sum(positive.values())

    if total == 0:
        return {}

    if max_keep <= 0 or total <= max_keep:
        return positive

    raw = {k: (v * max_keep / total) for k, v in positive.items()}
    alloc = {k: int(math.floor(raw[k])) for k in positive}
    used = sum(alloc.values())
    remaining = max_keep - used

    if remaining > 0:
        order = sorted(
            positive.keys(),
            key=lambda k: (raw[k] - alloc[k], positive[k], k),
            reverse=True,
        )
        for k in order[:remaining]:
            alloc[k] += 1

    return {k: v for k, v in alloc.items() if v > 0}


def stable_symbol_seed(symbol: str, frequency: str, random_state: int) -> int:
    freq_code = {"daily": 11, "weekly": 29, "monthly": 47}[frequency]
    value = freq_code + 1009 * random_state
    for i, ch in enumerate(symbol):
        value += (i + 1) * ord(ch)
    return int(value % (2**32 - 1))


def analyze_frequency_sequences(
    all_data: Dict[str, pd.DataFrame],
    frequency: str,
    test_size: float,
    sequence_length: int,
    skip_log_limit: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    analysis_records: List[Dict[str, Any]] = []
    skipped_records: List[Dict[str, str]] = []
    printed = 0
    total_symbols = len(all_data)

    live_log(f"{frequency}: sequence analysis started for {total_symbols} symbols")

    for idx, (symbol, raw_df) in enumerate(all_data.items(), start=1):
        try:
            resampled = resample_ohlcv(raw_df, frequency)
            if resampled.empty:
                raise ValueError("no rows after resampling")

            with_target = build_features(resampled, frequency, include_target=True)
            without_target = build_features(resampled, frequency, include_target=False)

            n_with_target = len(with_target)
            split_idx = time_split_point(n_with_target, test_size) if n_with_target > 0 else 0

            train_available = max(0, split_idx - (sequence_length - 1))
            test_available = max(0, n_with_target - max(split_idx, sequence_length - 1))
            latest_available = len(without_target) >= sequence_length

            if train_available == 0 and test_available == 0 and not latest_available:
                raise ValueError("not enough rows for requested sequence length")

            analysis_records.append(
                {
                    "symbol": symbol,
                    "train_available": int(train_available),
                    "test_available": int(test_available),
                    "latest_available": bool(latest_available),
                    "rows_with_target": int(n_with_target),
                    "rows_without_target": int(len(without_target)),
                }
            )
        except Exception as exc:
            reason = str(exc)
            skipped_records.append({"symbol": symbol, "reason": reason})
            if skip_log_limit > 0 and printed < skip_log_limit:
                live_log(f"Skipping {symbol} for {frequency}: {reason}")
                printed += 1

        if idx % PROGRESS_EVERY_SYMBOLS == 0 or idx == total_symbols:
            live_log(f"{frequency}: analyzed {idx}/{total_symbols} symbols")

    if skip_log_limit > 0 and printed >= skip_log_limit and len(skipped_records) > skip_log_limit:
        live_log(f"... plus {len(skipped_records) - skip_log_limit} more skipped symbols for {frequency}")

    if not analysis_records:
        raise RuntimeError(f"No usable series for frequency={frequency}")

    analysis_df = pd.DataFrame(analysis_records)
    skipped_df = pd.DataFrame(skipped_records)
    return analysis_df, skipped_df


def build_frequency_sequence_samples(
    all_data: Dict[str, pd.DataFrame],
    frequency: str,
    test_size: float,
    sequence_length: int,
    analysis_df: pd.DataFrame,
    train_alloc: Dict[str, int],
    test_alloc: Dict[str, int],
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    cols = feature_columns()
    info_by_symbol = {
        row["symbol"]: row
        for _, row in analysis_df.iterrows()
    }

    train_sequences: List[np.ndarray] = []
    train_targets: List[float] = []

    test_sequences: List[np.ndarray] = []
    test_meta: List[Dict[str, Any]] = []

    latest_sequences: List[np.ndarray] = []
    latest_meta: List[Dict[str, Any]] = []

    total_symbols = len(all_data)
    live_log(f"{frequency}: building sampled sequences ...")

    for idx, (symbol, raw_df) in enumerate(all_data.items(), start=1):
        info = info_by_symbol.get(symbol)
        if info is None:
            if idx % PROGRESS_EVERY_SYMBOLS == 0 or idx == total_symbols:
                live_log(f"{frequency}: built sequences for {idx}/{total_symbols} symbols")
            continue

        keep_train = int(train_alloc.get(symbol, 0))
        keep_test = int(test_alloc.get(symbol, 0))
        need_latest = bool(info["latest_available"])

        if keep_train == 0 and keep_test == 0 and not need_latest:
            if idx % PROGRESS_EVERY_SYMBOLS == 0 or idx == total_symbols:
                live_log(f"{frequency}: built sequences for {idx}/{total_symbols} symbols")
            continue

        resampled = resample_ohlcv(raw_df, frequency)
        with_target = build_features(resampled, frequency, include_target=True)
        without_target = build_features(resampled, frequency, include_target=False)

        feature_matrix = clip_numeric_array(with_target[cols].to_numpy(dtype=np.float64)).astype(np.float32, copy=False)
        target_array = np.clip(
            with_target["TargetLogReturn"].to_numpy(dtype=np.float64),
            -MAX_ABS_TARGET_LOG_RETURN,
            MAX_ABS_TARGET_LOG_RETURN,
        ).astype(np.float32, copy=False)

        split_idx = time_split_point(len(with_target), test_size)
        symbol_rng = np.random.default_rng(stable_symbol_seed(symbol, frequency, random_state))

        if keep_train > 0:
            train_endpoints = np.arange(sequence_length - 1, split_idx, dtype=np.int64)
            if keep_train < len(train_endpoints):
                train_endpoints = np.sort(symbol_rng.choice(train_endpoints, size=keep_train, replace=False))
            for end_idx in train_endpoints:
                seq = feature_matrix[end_idx - sequence_length + 1 : end_idx + 1].copy()
                train_sequences.append(seq)
                train_targets.append(float(target_array[end_idx]))

        if keep_test > 0:
            test_start = max(split_idx, sequence_length - 1)
            test_endpoints = np.arange(test_start, len(with_target), dtype=np.int64)
            if keep_test < len(test_endpoints):
                test_endpoints = np.sort(symbol_rng.choice(test_endpoints, size=keep_test, replace=False))
            for end_idx in test_endpoints:
                seq = feature_matrix[end_idx - sequence_length + 1 : end_idx + 1].copy()
                row = with_target.iloc[int(end_idx)]
                test_sequences.append(seq)
                test_meta.append(
                    {
                        "Symbol": row["Symbol"],
                        "Date": row["Date"],
                        "ForecastDate": row["ForecastDate"],
                        "Close": float(row["Close"]),
                        "NextClose": float(row["NextClose"]),
                        "TargetLogReturn": float(row["TargetLogReturn"]),
                    }
                )

        if need_latest:
            latest_feature_matrix = clip_numeric_array(
                without_target[cols].to_numpy(dtype=np.float64)
            ).astype(np.float32, copy=False)
            if len(latest_feature_matrix) >= sequence_length:
                seq = latest_feature_matrix[-sequence_length:].copy()
                row = without_target.iloc[-1].copy()
                forecast_date = next_period_date(pd.Timestamp(row["Date"]), frequency)
                latest_sequences.append(seq)
                latest_meta.append(
                    {
                        "Symbol": row["Symbol"],
                        "Date": row["Date"],
                        "ForecastDate": forecast_date,
                        "Close": float(row["Close"]),
                    }
                )

        if idx % PROGRESS_EVERY_SYMBOLS == 0 or idx == total_symbols:
            live_log(f"{frequency}: built sequences for {idx}/{total_symbols} symbols")

    X_train = (
        np.stack(train_sequences).astype(np.float32)
        if train_sequences
        else np.empty((0, sequence_length, len(cols)), dtype=np.float32)
    )
    y_train = np.asarray(train_targets, dtype=np.float32) if train_targets else np.empty((0,), dtype=np.float32)
    X_test = (
        np.stack(test_sequences).astype(np.float32)
        if test_sequences
        else np.empty((0, sequence_length, len(cols)), dtype=np.float32)
    )
    X_latest = (
        np.stack(latest_sequences).astype(np.float32)
        if latest_sequences
        else np.empty((0, sequence_length, len(cols)), dtype=np.float32)
    )

    test_meta_df = pd.DataFrame(test_meta)
    latest_meta_df = pd.DataFrame(latest_meta)

    return X_train, y_train, test_meta_df, X_test, latest_meta_df, X_latest


def prepare_frequency_sequences(
    all_data: Dict[str, pd.DataFrame],
    frequency: str,
    test_size: float,
    sequence_length: int,
    max_train_rows: int,
    max_test_rows: int,
    skip_log_limit: int,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, pd.DataFrame, Dict[str, int]]:
    analysis_df, skipped_df = analyze_frequency_sequences(
        all_data=all_data,
        frequency=frequency,
        test_size=test_size,
        sequence_length=sequence_length,
        skip_log_limit=skip_log_limit,
    )

    total_train_available = int(analysis_df["train_available"].sum())
    total_test_available = int(analysis_df["test_available"].sum())
    total_latest_available = int(analysis_df["latest_available"].sum())

    train_alloc = allocate_sample_counts(
        {row["symbol"]: int(row["train_available"]) for _, row in analysis_df.iterrows()},
        max_train_rows,
    )
    test_alloc = allocate_sample_counts(
        {row["symbol"]: int(row["test_available"]) for _, row in analysis_df.iterrows()},
        max_test_rows,
    )

    live_log(
        f"{frequency}: available sequences -> "
        f"train={total_train_available}, test={total_test_available}, latest={total_latest_available}"
    )
    live_log(
        f"{frequency}: keeping sequences -> "
        f"train={sum(train_alloc.values())}, test={sum(test_alloc.values())}, latest={total_latest_available}"
    )

    X_train, y_train, test_meta_df, X_test, latest_meta_df, X_latest = build_frequency_sequence_samples(
        all_data=all_data,
        frequency=frequency,
        test_size=test_size,
        sequence_length=sequence_length,
        analysis_df=analysis_df,
        train_alloc=train_alloc,
        test_alloc=test_alloc,
        random_state=random_state,
    )

    live_log(
        f"{frequency}: sequence preparation finished "
        f"(train_kept={len(X_train)}, test_kept={len(X_test)}, latest_rows={len(X_latest)})"
    )

    stats = {
        "train_sequences_before_cap": total_train_available,
        "test_sequences_before_cap": total_test_available,
        "latest_rows": total_latest_available,
        "train_sequences_kept": int(len(X_train)),
        "test_sequences_kept": int(len(X_test)),
        "symbols_used": int(len(analysis_df)),
        "symbols_skipped": int(len(skipped_df)),
    }

    return X_train, y_train, test_meta_df, X_test, latest_meta_df, X_latest, skipped_df, stats


def transform_sequences(preprocessor: Pipeline, X_raw: np.ndarray) -> np.ndarray:
    if X_raw.size == 0:
        return X_raw.astype(np.float32)
    n_samples, seq_len, n_features = X_raw.shape
    flat = X_raw.reshape(-1, n_features)
    flat_scaled = preprocessor.transform(flat)
    return flat_scaled.reshape(n_samples, seq_len, n_features).astype(np.float32, copy=False)


class LSTMRegressor(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=lstm_dropout,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x)
        last_hidden = h_n[-1]
        out = self.head(last_hidden)
        return out.squeeze(-1)


def fit_lstm_with_progress(
    X_train_raw: np.ndarray,
    y_train_raw: np.ndarray,
    hidden_size: int,
    num_layers: int,
    dropout: float,
    learning_rate: float,
    weight_decay: float,
    grad_clip: float,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[Pipeline, StandardScaler, LSTMRegressor]:
    n_samples_raw = X_train_raw.shape[0]
    if n_samples_raw == 0:
        raise ValueError("X_train_raw is empty")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0")

    live_log(f"Preparing training sequences: {n_samples_raw}")

    t0 = time.time()
    preprocessor = build_preprocessor()
    live_log("Preprocessing started ...")
    flat_train = X_train_raw.reshape(-1, X_train_raw.shape[-1])
    preprocessor.fit(flat_train)
    X_train = transform_sequences(preprocessor, X_train_raw)
    live_log(f"Preprocessing finished in {time.time() - t0:.2f} seconds")

    t1 = time.time()
    target_scaler = StandardScaler()
    live_log("Target scaling started ...")
    y_train = target_scaler.fit_transform(y_train_raw.reshape(-1, 1)).ravel().astype(np.float32, copy=False)
    live_log(f"Target scaling finished in {time.time() - t1:.2f} seconds")

    model = LSTMRegressor(
        input_size=X_train.shape[-1],
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train),
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    loss_fn = nn.MSELoss()

    live_log(f"Training started on {device}: {epochs} epochs, {len(loader)} steps per epoch")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_start = time.time()
        LOGGER.start_epoch(epoch, epochs)

        for step, (xb, yb) in enumerate(loader, start=1):
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()

            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

            optimizer.step()

            progress = step / max(1, len(loader))
            LOGGER.update_epoch(epoch, epochs, progress, float(loss.detach().item()))

        LOGGER.finish_epoch(epoch, epochs, time.time() - epoch_start)

    return preprocessor, target_scaler, model


def predict_log_returns(
    preprocessor: Pipeline,
    target_scaler: StandardScaler,
    model: LSTMRegressor,
    X_raw: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    if X_raw.size == 0:
        return np.empty((0,), dtype=np.float64)

    X = transform_sequences(preprocessor, X_raw)
    dataset = TensorDataset(torch.from_numpy(X))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    preds_scaled: List[np.ndarray] = []
    model.eval()

    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            pred = model(xb).detach().cpu().numpy()
            preds_scaled.append(pred)

    pred_scaled = np.concatenate(preds_scaled).reshape(-1, 1)
    pred_log_returns = target_scaler.inverse_transform(pred_scaled).ravel()
    return np.clip(pred_log_returns, -MAX_ABS_TARGET_LOG_RETURN, MAX_ABS_TARGET_LOG_RETURN)


def safe_log_return_to_price(last_close: np.ndarray, pred_log_return: np.ndarray) -> np.ndarray:
    pred_log_return = np.clip(pred_log_return, -MAX_ABS_TARGET_LOG_RETURN, MAX_ABS_TARGET_LOG_RETURN)
    return last_close * np.exp(pred_log_return)


def evaluate_predictions(meta_df: pd.DataFrame, pred_log_returns: np.ndarray) -> Tuple[pd.DataFrame, Dict[str, float]]:
    pred_log_returns = np.clip(
        np.asarray(pred_log_returns, dtype=np.float64),
        -MAX_ABS_TARGET_LOG_RETURN,
        MAX_ABS_TARGET_LOG_RETURN,
    )

    eval_df = meta_df.copy()
    eval_df["PredictedLogReturn"] = pred_log_returns
    eval_df["PredictedReturn"] = np.exp(eval_df["PredictedLogReturn"]) - 1.0
    eval_df["ActualReturn"] = np.exp(eval_df["TargetLogReturn"]) - 1.0
    eval_df["PredictedNextClose"] = safe_log_return_to_price(
        eval_df["Close"].to_numpy(dtype=np.float64),
        pred_log_returns,
    )
    eval_df["AbsoluteError"] = (eval_df["NextClose"] - eval_df["PredictedNextClose"]).abs()
    eval_df["PctError"] = eval_df["AbsoluteError"] / eval_df["NextClose"].replace(0, np.nan)

    y_true_close = eval_df["NextClose"].to_numpy(dtype=np.float64)
    y_pred_close = eval_df["PredictedNextClose"].to_numpy(dtype=np.float64)
    y_true_log = eval_df["TargetLogReturn"].to_numpy(dtype=np.float64)
    y_pred_log = eval_df["PredictedLogReturn"].to_numpy(dtype=np.float64)

    metrics = {
        "samples": int(len(eval_df)),
        "mae_close": float(mean_absolute_error(y_true_close, y_pred_close)),
        "rmse_close": float(np.sqrt(mean_squared_error(y_true_close, y_pred_close))),
        "r2_close": float(r2_score(y_true_close, y_pred_close)),
        "mape_close": float(np.nanmean(eval_df["PctError"].to_numpy(dtype=np.float64)) * 100.0),
        "mae_log_return": float(mean_absolute_error(y_true_log, y_pred_log)),
        "rmse_log_return": float(np.sqrt(mean_squared_error(y_true_log, y_pred_log))),
        "r2_log_return": float(r2_score(y_true_log, y_pred_log)),
    }
    return eval_df, metrics


def empty_metrics() -> Dict[str, float]:
    return {
        "samples": 0,
        "mae_close": float("nan"),
        "rmse_close": float("nan"),
        "r2_close": float("nan"),
        "mape_close": float("nan"),
        "mae_log_return": float("nan"),
        "rmse_log_return": float("nan"),
        "r2_log_return": float("nan"),
    }


def train_for_frequency(
    all_data: Dict[str, pd.DataFrame],
    frequency: str,
    output_dir: Path,
    test_size: float,
    random_state: int,
    max_iter: int,
    max_train_rows: int,
    max_test_rows: int,
    sequence_length: int,
    hidden_size: int,
    num_layers: int,
    dropout: float,
    learning_rate: float,
    weight_decay: float,
    grad_clip: float,
    batch_size: int,
    skip_log_limit: int,
    device: torch.device,
) -> Dict[str, float]:
    live_log(f"\n=== Training frequency: {frequency} ===")

    X_train_raw, y_train_raw, test_meta_df, X_test_raw, latest_meta_df, X_latest_raw, skipped_df, stats = prepare_frequency_sequences(
        all_data=all_data,
        frequency=frequency,
        test_size=test_size,
        sequence_length=sequence_length,
        max_train_rows=max_train_rows,
        max_test_rows=max_test_rows,
        skip_log_limit=skip_log_limit,
        random_state=random_state,
    )

    skipped_df.to_csv(output_dir / f"{frequency}_skipped_symbols.csv", index=False)

    if len(X_train_raw) == 0:
        raise RuntimeError(f"No training sequences available for frequency={frequency}")

    live_log(
        f"{frequency}: symbols_used={stats['symbols_used']}, "
        f"train_sequences={len(X_train_raw)} (before cap={stats['train_sequences_before_cap']}), "
        f"test_sequences={len(X_test_raw)} (before cap={stats['test_sequences_before_cap']})"
    )
    live_log(f"{frequency}: training for {max_iter} epochs ...")

    preprocessor, target_scaler, model = fit_lstm_with_progress(
        X_train_raw=X_train_raw,
        y_train_raw=y_train_raw,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        grad_clip=grad_clip,
        epochs=max_iter,
        batch_size=batch_size,
        device=device,
    )

    if len(X_test_raw) > 0:
        live_log(f"{frequency}: evaluating test predictions ...")
        pred_log_returns = predict_log_returns(
            preprocessor=preprocessor,
            target_scaler=target_scaler,
            model=model,
            X_raw=X_test_raw,
            batch_size=batch_size,
            device=device,
        )
        eval_df, metrics = evaluate_predictions(test_meta_df, pred_log_returns)
        eval_df.insert(0, "Frequency", frequency)
        eval_df.to_csv(output_dir / f"{frequency}_test_predictions.csv", index=False)
    else:
        metrics = empty_metrics()
        pd.DataFrame().to_csv(output_dir / f"{frequency}_test_predictions.csv", index=False)

    if len(X_latest_raw) > 0:
        live_log(f"{frequency}: generating next forecasts ...")
        latest_pred_log_returns = predict_log_returns(
            preprocessor=preprocessor,
            target_scaler=target_scaler,
            model=model,
            X_raw=X_latest_raw,
            batch_size=batch_size,
            device=device,
        )

        forecasts = latest_meta_df.copy()
        forecasts.insert(0, "Frequency", frequency)
        forecasts["PredictedLogReturn"] = latest_pred_log_returns
        forecasts["PredictedReturn"] = np.exp(forecasts["PredictedLogReturn"]) - 1.0
        forecasts["PredictedNextClose"] = safe_log_return_to_price(
            forecasts["Close"].to_numpy(dtype=np.float64),
            latest_pred_log_returns,
        )
        forecasts.rename(columns={"Date": "LastObservedDate", "Close": "LastClose"}, inplace=True)
        forecasts.to_csv(output_dir / f"{frequency}_next_forecasts.csv", index=False)
    else:
        pd.DataFrame().to_csv(output_dir / f"{frequency}_next_forecasts.csv", index=False)

    joblib.dump(
        {
            "preprocessor": preprocessor,
            "target_scaler": target_scaler,
            "feature_columns": feature_columns(),
            "frequency": frequency,
            "metrics": metrics,
            "sequence_length": sequence_length,
        },
        output_dir / f"{frequency}_lstm_preprocessing.joblib",
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_size": len(feature_columns()),
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "dropout": dropout,
            "sequence_length": sequence_length,
            "frequency": frequency,
            "metrics": metrics,
        },
        output_dir / f"{frequency}_lstm_model.pt",
    )

    metrics_row = {
        "frequency": frequency,
        **metrics,
        "sequence_length": int(sequence_length),
        "train_sequences": int(len(X_train_raw)),
        "train_sequences_before_cap": int(stats["train_sequences_before_cap"]),
        "test_sequences": int(len(X_test_raw)),
        "test_sequences_before_cap": int(stats["test_sequences_before_cap"]),
        "symbols_used": int(stats["symbols_used"]),
        "symbols_skipped": int(stats["symbols_skipped"]),
    }

    with open(output_dir / f"{frequency}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_row, f, indent=2)

    live_log(
        f"{frequency.capitalize()} done -> "
        f"MAE(close)={metrics['mae_close']}, "
        f"RMSE(close)={metrics['rmse_close']}, "
        f"R2(close)={metrics['r2_close']}, "
        f"MAPE(close)={metrics['mape_close']}"
    )
    return metrics_row


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True, write_through=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True, write_through=True)

    configure_runtime_warnings()
    args = parse_args()
    seed_everything(args.random_state)
    device = choose_device()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_data, skipped_load_df = load_all_files(
        input_dir=input_dir,
        max_files=args.max_files,
        skip_log_limit=args.skip_log_limit,
    )
    skipped_load_df.to_csv(output_dir / "loading_skipped_files.csv", index=False)

    live_log(f"Loaded {len(all_data)} valid symbols from {input_dir}")
    live_log(f"Using device: {device}")

    summary_rows: List[Dict[str, float]] = []
    all_forecasts: List[pd.DataFrame] = []

    for frequency in ["daily", "weekly", "monthly"]:
        try:
            metrics_row = train_for_frequency(
                all_data=all_data,
                frequency=frequency,
                output_dir=output_dir,
                test_size=args.test_size,
                random_state=args.random_state,
                max_iter=args.max_iter,
                max_train_rows=args.max_train_rows,
                max_test_rows=args.max_test_rows,
                sequence_length=args.sequence_length,
                hidden_size=args.hidden_size,
                num_layers=args.num_layers,
                dropout=args.dropout,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                grad_clip=args.grad_clip,
                batch_size=args.batch_size,
                skip_log_limit=args.skip_log_limit,
                device=device,
            )
            summary_rows.append(metrics_row)

            forecast_path = output_dir / f"{frequency}_next_forecasts.csv"
            if forecast_path.exists():
                df_forecast = pd.read_csv(forecast_path)
                if not df_forecast.empty:
                    all_forecasts.append(df_forecast)
        except Exception as exc:
            live_log(f"Could not complete {frequency}: {exc}")

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(output_dir / "metrics_summary.csv", index=False)
        live_log(f"Saved metrics summary to {output_dir / 'metrics_summary.csv'}")

    if all_forecasts:
        pd.concat(all_forecasts, ignore_index=True).to_csv(output_dir / "all_next_forecasts.csv", index=False)
        live_log(f"Saved combined forecasts to {output_dir / 'all_next_forecasts.csv'}")

    live_log("Done.")


if __name__ == "__main__":
    main()