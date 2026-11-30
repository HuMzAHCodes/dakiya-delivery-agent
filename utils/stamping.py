"""Helpers that put the group stamp on every output.

The OEL does not mark any plot, table, log or screen without every member's
full name and CMS ID. Using these helpers instead of plain print / savefig /
to_csv makes the stamp impossible to forget.
"""

from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

import config

STAMP_FONT_SIZE: int = 8
FIGURE_DPI: int = 200


def stamp_figure(figure: Figure) -> Figure:
    """Add the stamp as a small grey footer on a matplotlib figure.

    Args:
        figure: Any matplotlib Figure.

    Returns:
        The same figure, so calls can be chained.
    """
    figure.text(0.5, 0.005, config.STAMP, ha="center", va="bottom",
                fontsize=STAMP_FONT_SIZE, color="dimgray")
    return figure


def save_stamped_figure(figure: Figure, path: str | Path) -> Path:
    """Stamp a figure and save it, creating the folder if needed.

    bbox_inches="tight" keeps the footer inside the saved image.

    Args:
        figure: The figure to save.
        path: Destination file, e.g. outputs/part_a/grid.png.

    Returns:
        The path written.
    """
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stamp_figure(figure)
    figure.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    return output_path


def stamped_text(text: str) -> str:
    """Wrap console text with the stamp above it.

    Args:
        text: Log or result text.

    Returns:
        The text with a stamp header line.
    """
    return f"[{config.STAMP}]\n{text}"


def print_stamped(text: str) -> None:
    """Print console output with the stamp header.

    Args:
        text: Log or result text.
    """
    print(stamped_text(text))


def _dataframe_to_markdown(dataframe: pd.DataFrame) -> str:
    """Format a DataFrame as a markdown table without extra dependencies.

    Args:
        dataframe: The table.

    Returns:
        Markdown table text.
    """
    headers = [str(column) for column in dataframe.columns]
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    for row in dataframe.itertuples(index=False):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def format_stamped_table(dataframe: pd.DataFrame, title: str) -> str:
    """Format a table for the console with a title and the stamp.

    Args:
        dataframe: The table.
        title: Short description shown above it.

    Returns:
        Printable text.
    """
    return f"{title}\n{dataframe.to_string(index=False)}\n{config.STAMP}"


def save_stamped_table(dataframe: pd.DataFrame, path: str | Path, title: str = "") -> Path:
    """Save a table with the stamp, as CSV or markdown depending on the extension.

    CSV: the first line is "# <stamp>", so read it back with
    pandas.read_csv(path, comment="#").
    Markdown (.md): title, stamp line, then the table.

    Args:
        dataframe: The table.
        path: Destination ending in .csv or .md.
        title: Optional title (used in markdown).

    Returns:
        The path written.

    Raises:
        ValueError: If the extension is neither .csv nor .md.
    """
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.suffix == ".csv":
        with output_path.open("w", encoding="utf-8", newline="") as csv_file:
            csv_file.write(f"# {config.STAMP}\n")
            dataframe.to_csv(csv_file, index=False)
    elif output_path.suffix == ".md":
        heading = f"**{title}**\n\n" if title else ""
        output_path.write_text(
            f"{heading}{config.STAMP}\n\n{_dataframe_to_markdown(dataframe)}\n", encoding="utf-8"
        )
    else:
        raise ValueError("Table path must end in .csv or .md")
    return output_path
