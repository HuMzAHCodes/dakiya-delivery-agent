"""Tests for utils/stamping.py: every saved output carries the stamp."""

import matplotlib

matplotlib.use("Agg")  # no window needed when testing

import matplotlib.pyplot as plt
import pandas as pd
import pytest

import config
from utils.stamping import save_stamped_figure, save_stamped_table, stamped_text


def test_stamped_text_has_stamp():
    assert stamped_text("hello").startswith(f"[{config.STAMP}]")


def test_figure_saved_with_stamp(tmp_path):
    figure, axes = plt.subplots()
    axes.plot([0, 1], [0, 1])
    output_path = save_stamped_figure(figure, tmp_path / "plots" / "line.png")
    plt.close(figure)
    assert output_path.exists()
    assert any(text.get_text() == config.STAMP for text in figure.texts)


def test_csv_table_first_line_is_stamp(tmp_path):
    table = pd.DataFrame({"algorithm": ["bfs", "astar"], "cost": [10, 8]})
    output_path = save_stamped_table(table, tmp_path / "table.csv")
    assert output_path.read_text(encoding="utf-8").splitlines()[0] == f"# {config.STAMP}"
    assert pd.read_csv(output_path, comment="#").equals(table)


def test_markdown_table_has_stamp(tmp_path):
    table = pd.DataFrame({"algorithm": ["bfs"], "cost": [10]})
    text = save_stamped_table(table, tmp_path / "table.md", title="Costs").read_text(encoding="utf-8")
    assert config.STAMP in text
    assert "| algorithm | cost |" in text


def test_unknown_table_extension_rejected(tmp_path):
    with pytest.raises(ValueError):
        save_stamped_table(pd.DataFrame({"a": [1]}), tmp_path / "table.txt")
