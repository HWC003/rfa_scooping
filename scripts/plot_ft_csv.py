import csv
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt


FIELDS = ["fx", "fy", "fz", "mx", "my", "mz"]
LABELS = ["Fx", "Fy", "Fz", "Mx", "My", "Mz"]
UNITS = ["Force", "Force", "Force", "Torque", "Torque", "Torque"]
COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]
RECORDINGS_DIR = Path(__file__).resolve().parents[1] / "data" / "recordings"
SESSION_NAME = "session_20260519_112723_606"
CSV_FILE = RECORDINGS_DIR / SESSION_NAME / "ft_sensor_data.csv"


def _parse_timestamp(value: str) -> datetime:
    value = value.strip()
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        pass

    # Fallback for timestamps that may be missing microseconds.
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    raise ValueError(f"Could not parse timestamp: {value!r}")


def load_csv_data(csv_path: Path):
    times = []
    series = {field: [] for field in FIELDS}

    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"No header row found in {csv_path}")

        rows = list(reader)
        if not rows:
            raise ValueError(f"No data rows found in {csv_path}")

        has_elapsed = "elapsed_s" in reader.fieldnames
        has_timestamp = "timestamp" in reader.fieldnames

        if has_elapsed:
            for row in rows:
                times.append(float(row["elapsed_s"]))
        elif has_timestamp:
            start_time = _parse_timestamp(rows[0]["timestamp"])
            for row in rows:
                current_time = _parse_timestamp(row["timestamp"])
                times.append((current_time - start_time).total_seconds())
        else:
            raise ValueError("CSV must contain either 'elapsed_s' or 'timestamp' column")

        for row in rows:
            for field in FIELDS:
                series[field].append(float(row[field]))

    return times, series


def plot_data(csv_path: Path):
    times, series = load_csv_data(csv_path)

    fig, axes = plt.subplots(6, 1, figsize=(12, 10), sharex=True)
    fig.suptitle(f"FT Sensor Data: {csv_path.name}")

    for ax, field, label, unit, color in zip(axes, FIELDS, LABELS, UNITS, COLORS):
        ax.plot(times, series[field], color=color, linewidth=1.2)
        ax.set_ylabel(unit)
        ax.set_title(label, loc="left")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    plt.show()


def main():
    csv_path = CSV_FILE.expanduser().resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    plot_data(csv_path)


if __name__ == "__main__":
    main()
