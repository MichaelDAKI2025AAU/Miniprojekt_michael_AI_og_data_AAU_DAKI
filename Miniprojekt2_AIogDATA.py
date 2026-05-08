from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


DATA_PATH = (
    Path(__file__).resolve().parent
    / "archive (3)"
    / "AMZN_2006-01-01_to_2018-01-01.csv"
)

FULL_SERIES_WINDOW = 100
ZOOM_WINDOW = 10
ZOOM_START = "2017-01-01"
ZOOM_END = "2017-12-31"


def prepare_signal_frame(dataframe: pd.DataFrame, column_name: str) -> pd.DataFrame:
    signal_frame = dataframe[["Date", column_name]].copy()
    # Centered windows give cleaner visual comparison, but they are non-causal
    # because each smoothed value depends on both past and future samples.
    signal_frame["Smooth_Full"] = signal_frame[column_name].rolling(
        window=FULL_SERIES_WINDOW,
        center=True,
    ).mean()
    signal_frame["Smooth_Zoom"] = signal_frame[column_name].rolling(
        window=ZOOM_WINDOW,
        center=True,
    ).mean()
    signal_frame["Noise_Component"] = signal_frame[column_name] - signal_frame["Smooth_Zoom"]
    return signal_frame


def summarize_noise(signal_frame: pd.DataFrame, column_name: str) -> dict[str, float | str]:
    zoom_mask = (signal_frame["Date"] >= ZOOM_START) & (signal_frame["Date"] <= ZOOM_END)
    zoom_frame = signal_frame.loc[zoom_mask].dropna(subset=["Smooth_Zoom"]).copy()

    raw_std = zoom_frame[column_name].std()
    residual_std = zoom_frame["Noise_Component"].std()
    reduction_pct = (1 - (residual_std / raw_std)) * 100

    return {
        "Signal": column_name,
        "Raw std": raw_std,
        "Residual std": residual_std,
        "Reduction %": reduction_pct,
    }


def add_summary_table(summary_axis, summary_row: dict[str, float | str]) -> None:
    summary_axis.axis("off")

    summary_table = summary_axis.table(
        cellText=[
            [
                summary_row["Signal"],
                f"{summary_row['Raw std']:,.2f}",
                f"{summary_row['Residual std']:,.2f}",
                f"{summary_row['Reduction %']:.1f}%",
            ]
        ],
        colLabels=["Signal", "Raw std", "Residual std", "Reduction"],
        cellLoc="center",
        loc="center",
    )
    summary_table.auto_set_font_size(False)
    summary_table.set_fontsize(11)
    summary_table.scale(1.0, 1.8)

    for (row_index, col_index), cell in summary_table.get_celld().items():
        cell.set_edgecolor("#4f4f4f")
        if row_index == 0:
            cell.set_facecolor("#d9e8f5")
            cell.set_text_props(weight="bold")
        else:
            cell.set_facecolor("#f8f8f8")

    summary_axis.set_title(
        f"Numerical noise assessment for {ZOOM_START} to {ZOOM_END}",
        fontsize=12,
        pad=10,
    )
    summary_axis.text(
        0.5,
        -0.20,
        "Method note: center=True is used for clearer visualization, so smoothing is non-causal and uses future samples.\n"
        "Why volume and high-low range are included: they make local variation more visible than closing price alone.",
        ha="center",
        va="top",
        fontsize=10,
        transform=summary_axis.transAxes,
    )


def plot_signal_row(
    axes_row,
    signal_frame: pd.DataFrame,
    column_name: str,
    figure_title: str,
    y_label: str,
) -> None:
    zoom_mask = (signal_frame["Date"] >= ZOOM_START) & (signal_frame["Date"] <= ZOOM_END)
    zoom_frame = signal_frame.loc[zoom_mask].copy()

    axes_row[0].plot(
        signal_frame["Date"],
        signal_frame[column_name],
        color="steelblue",
        linewidth=1.0,
        label="Raw data",
    )
    axes_row[0].plot(
        signal_frame["Date"],
        signal_frame["Smooth_Full"],
        color="darkorange",
        linewidth=2.0,
        label=f"Moving average ({FULL_SERIES_WINDOW} days)",
    )
    axes_row[0].axvspan(pd.Timestamp(ZOOM_START), pd.Timestamp(ZOOM_END), color="grey", alpha=0.2)
    axes_row[0].set_title(f"{figure_title}: full series")
    axes_row[0].set_xlabel("Date")
    axes_row[0].set_ylabel(y_label)
    axes_row[0].legend()
    axes_row[0].grid(True, alpha=0.3)

    axes_row[1].plot(
        zoom_frame["Date"],
        zoom_frame[column_name],
        color="steelblue",
        linewidth=1.0,
        label="Before",
    )
    axes_row[1].plot(
        zoom_frame["Date"],
        zoom_frame["Smooth_Zoom"],
        color="darkorange",
        linewidth=2.0,
        label=f"After ({ZOOM_WINDOW} days)",
    )
    axes_row[1].set_title(f"{figure_title}: 12-month zoom")
    axes_row[1].set_xlabel("Date")
    axes_row[1].set_ylabel(y_label)
    axes_row[1].legend()
    axes_row[1].grid(True, alpha=0.3)

    axes_row[2].plot(
        zoom_frame["Date"],
        zoom_frame["Noise_Component"],
        color="firebrick",
        linewidth=1.0,
        label="Raw - smoothed",
    )
    axes_row[2].axhline(0, color="black", linewidth=1.0, linestyle="--")
    axes_row[2].set_title(f"{figure_title}: visible noise component")
    axes_row[2].set_xlabel("Date")
    axes_row[2].set_ylabel("Deviation")
    axes_row[2].legend()
    axes_row[2].grid(True, alpha=0.3)


def create_signal_figure(
    signal_frame: pd.DataFrame,
    column_name: str,
    figure_title: str,
    y_label: str,
    summary_row: dict[str, float | str],
) -> None:
    fig = plt.figure(figsize=(14, 9))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1], width_ratios=[1, 1])

    axes_row = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, 0]),
    ]
    summary_axis = fig.add_subplot(grid[1, 1])

    plot_signal_row(axes_row, signal_frame, column_name, figure_title, y_label)
    add_summary_table(summary_axis, summary_row)

    fig.suptitle(
        f"{figure_title}: 100-day full-series smoothing and 10-day zoom smoothing",
        fontsize=15,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.95])


data = pd.read_csv(DATA_PATH)

data["Date"] = pd.to_datetime(data["Date"])
data = data.sort_values("Date")
data["High_Low_Range"] = data["High"] - data["Low"]

close_frame = prepare_signal_frame(data, "Close")
volume_frame = prepare_signal_frame(data, "Volume")
range_frame = prepare_signal_frame(data, "High_Low_Range")

close_summary = summarize_noise(close_frame, "Close")
volume_summary = summarize_noise(volume_frame, "Volume")
range_summary = summarize_noise(range_frame, "High_Low_Range")

create_signal_figure(
    close_frame,
    "Close",
    "AMZN closing price",
    "Price (USD)",
    close_summary,
)
create_signal_figure(
    volume_frame,
    "Volume",
    "AMZN trading volume",
    "Volume",
    volume_summary,
)
create_signal_figure(
    range_frame,
    "High_Low_Range",
    "AMZN daily high-low range",
    "Range (USD)",
    range_summary,
)
plt.show()
