"""Render the editable full manuscript using the existing study renderer."""

from pathlib import Path

from nba_study.report import _pdf
from render_writing_sample import leakage_figure


def main():
    root = Path(__file__).resolve().parents[1]
    directory = root / "reports/manuscript"
    source = directory / "nba-leakage-manuscript.md"
    results = root / "artifacts/draft-v1/factorial_by_season.csv"
    if not results.is_file():
        results = root / "results/modern/factorial_by_season.csv"
    leakage_figure(results, directory / "figure-1-leakage-effects.png")
    _pdf(source.read_text(encoding="utf-8"), directory,
         filename="nba-leakage-working-paper.pdf",
         footer_text="NBA information leakage | Working paper, December 2026")
    print(directory / "nba-leakage-working-paper.pdf")


if __name__ == "__main__":
    main()
