"""Build the editable research manuscript, figures, and PDF from result tables."""

import argparse
from datetime import datetime
from html import escape
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RECIPE_NAMES = {
    "strict": "Pregame only", "current": "Plus target game",
    "future": "Plus later games", "full": "Full season",
}


def _table(header, rows):
    return "\n".join([
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
        *("| " + " | ".join(str(item) for item in row) + " |" for row in rows),
    ])


def _read(root, name):
    return pd.read_csv(root / f"{name}.csv", dtype={"season_id": str})


def _effect(row, lower="lower_95", upper="upper_95"):
    return f"{row['estimate']:+.4f} [{row[lower]:+.4f}, {row[upper]:+.4f}]"


def _figures(scores, cal, factorial, directory):
    colors = {"logistic": "#193f54", "boosted": "#a45c37", "elo": "#577834"}
    fig, ax = plt.subplots(figsize=(7.2, 2.65), layout="constrained")
    frame = scores.query('experiment == "factorial" and protocol == "P4"')
    for model in ("logistic", "boosted"):
        group = frame[frame.model.eq(model)].set_index("recipe").reindex(RECIPE_NAMES)
        ax.plot(list(RECIPE_NAMES.values()), group.log_loss, marker="o", label=model.capitalize(),
                color=colors[model], linewidth=1.8)
    ax.set(ylabel="Mean log loss", title="Same games and models, different information cutoffs")
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, loc="best")
    fig.savefig(directory / "figure-1-recipes.png", dpi=175)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 2.75), layout="constrained")
    ax.plot([0, 1], [0, 1], "--", color="#82929b", linewidth=1, label="Ideal")
    for model in ("elo", "logistic", "boosted"):
        group = cal.query('experiment == "protocol" and protocol == "P4" and recipe == "strict"')
        group = group[group.model.eq(model) & group["count"].gt(0)]
        ax.plot(group.mean_probability, group.event_rate, marker="o", markersize=3.2,
                color=colors[model], linewidth=1.25, label=model.capitalize())
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Average forecast", ylabel="Observed home-win rate",
           title="Pregame reliability, five chronological test seasons")
    ax.grid(alpha=.15)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    fig.savefig(directory / "figure-2-calibration.png", dpi=175)
    plt.close(fig)

    frame = factorial.query('phase == "all" and model == "logistic" and metric == "log_loss" and contrast == "joint"')
    frame = frame[frame.season_id.ne("all")].sort_values("season_id")
    fig, ax = plt.subplots(figsize=(7.0, 2.45), layout="constrained")
    x = np.arange(len(frame))
    value = frame.estimate.to_numpy()
    errors = np.vstack([np.maximum(0, value-frame.lower_95), np.maximum(0, frame.upper_95-value)])
    ax.errorbar(x, value, yerr=errors, fmt="o", color=colors["logistic"], capsize=3)
    ax.axhline(0, color="#82929b", linewidth=1, linestyle="--")
    ax.set_xticks(x, [f"{s[-4:]}–{(int(s[-4:])+1)%100:02d}" for s in frame.season_id])
    ax.set(ylabel="Log-loss reduction", title="Full-season contamination effect by test season")
    ax.grid(axis="y", alpha=.16)
    fig.savefig(directory / "figure-3-seasons.png", dpi=175)
    plt.close(fig)


def _manuscript(root):
    hyp = _read(root, "hypotheses").set_index("hypothesis")
    scores = _read(root, "scores")
    factorial = _read(root, "factorial_by_season")
    ranking = _read(root, "factorial_ranking")
    simulation = _read(root, "simulation")
    dm = _read(root, "dm")
    sources = _read(root, "data_provenance")
    status = _read(root, "phase_status")
    coverage = _read(root, "source_coverage")
    retro = _read(root, "retrospective_draws")
    calibration_metrics = _read(root, "brier_decomposition")
    freeze = json.loads((root / "freeze.json").read_text())
    stamp = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%d %B %Y").lstrip("0")
    experiment = scores.query('experiment == "factorial" and protocol == "P4"')
    main = scores.query('experiment == "protocol" and recipe == "strict"')
    logistics = main.query('model == "logistic" and protocol == "P4"').iloc[0]
    final = main.query('model == "logistic" and protocol == "P3"').iloc[0]
    reverse = ranking[ranking.reversal_vs_strict.astype(str).str.lower().eq("true")]
    season_reverse = reverse.query('season_id != "all" and phase == "all"')
    phase_reverse = reverse.query('season_id != "all" and phase != "all"')
    fit = factorial.query('season_id == "all" and phase == "all" and model == "logistic" and metric == "log_loss"').set_index("contrast")
    phase_fit = factorial.query('season_id != "all" and phase != "all" and model == "logistic" and metric == "log_loss" and contrast == "current_without_later"')
    phase_gain = {phase: np.average(group.estimate, weights=group.n_games)
                  for phase, group in phase_fit.groupby("phase")}
    p1 = main.query('model == "logistic" and protocol == "P1"').iloc[0]
    p2 = scores.query('experiment == "protocol" and model == "logistic" and protocol == "P2"').iloc[0]
    n_games = int(sources.games.sum())
    n_venues = int(coverage.venue_matches.sum())
    sim = simulation.pivot(index="scenario", columns="method", values="empirical_coverage")
    h = {key: hyp.loc[key] for key in ("H1", "H2", "H3")}
    effect_rows = [
        (key, f"{h[key]['n_games']:,}", _effect(h[key], "lower_adjusted", "upper_adjusted"), h[key]["decision"].capitalize())
        for key in h
    ]
    recipe_rows = []
    for recipe, name in RECIPE_NAMES.items():
        a = experiment.query('recipe == @recipe and model == "logistic"').iloc[0]
        b = experiment.query('recipe == @recipe and model == "boosted"').iloc[0]
        recipe_rows.append((name, f"{a.log_loss:.4f}", f"{b.log_loss:.4f}", f"{a.brier:.4f}", f"{b.brier:.4f}"))
    protocol_rows = []
    for row in scores.query('experiment == "protocol"').itertuples(index=False):
        protocol_rows.append((row.protocol, row.model, f"{row.n_games:,}", f"{row.log_loss:.4f}",
                              f"{row.brier:.4f}", f"{row.accuracy:.1%}"))
    summary_rows = []
    for row in dm.itertuples(index=False):
        summary_rows.append((row.comparison.replace("_", " "), f"{row.n_games:,}",
                             f"{row.game_weighted_effect:+.4f}",
                             f"[{row.lower_95:+.4f}, {row.upper_95:+.4f}]", f"{row.p_value:.3g}"))
    calibration_rows = [(r.model, f"{r.intercept:.3f}", f"{r.slope:.3f}", f"{r.reliability:.4f}",
                         f"{r.resolution:.4f}", f"{r.uncertainty:.4f}")
                        for r in calibration_metrics.query('experiment == "protocol" and protocol == "P4" and recipe == "strict"').itertuples()]
    supplement = []
    for (label, proto), part in scores[~scores.experiment.isin(["protocol", "factorial", "retrospective", "appendix", "schedule_ablation"])].groupby(["experiment", "protocol"]):
        for row in part.itertuples(index=False):
            supplement.append((label.replace("_", " "), proto, row.recipe, row.model, f"{row.n_games:,}", f"{row.log_loss:.4f}"))
    status_table = _table(["Component", "Draft status", "Evidence or limitation"], status.itertuples(index=False, name=None))
    citations = [
        "Horvat, T., Havaš, L., and Srpak, D. (2020). The Impact of Selecting a Validation Method in Machine Learning on Predicting Basketball Game Outcomes. [Symmetry 12(3), 431](https://www.mdpi.com/2073-8994/12/3/431).",
        "Yuan, L. et al. (2015). A mixture-of-modelers approach to forecasting NCAA tournament outcomes. [Journal of Quantitative Analysis in Sports](https://www.lukebornn.com/papers/yuan_jqas_2014.pdf).",
        "Kapoor, S. and Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. [Patterns](https://arxiv.org/abs/2207.07048).",
        "Kapoor, S. et al. (2024). REFORMS: Consensus-based recommendations for machine-learning-based science. [Science Advances](https://doi.org/10.1126/sciadv.adk3452).",
        "Walsh, C. and Joshi, A. (2024). Machine learning for sports betting: should model selection be based on accuracy or calibration? [Author manuscript](https://arxiv.org/abs/2303.06021).",
        "NBA Stats. [LeagueGameLog schema](https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoints/leaguegamelog.md), [2019–20 restart](https://www.nba.com/news/nba-nbpa-agree-season-restart), and [example official box score](https://www.nba.com/game/0022500147/box-score). Venue metadata use the NBA schedule archive and [GeoNames](https://www.geonames.org/) coordinates.",
    ]
    supplement_table = (_table(["Experiment", "Protocol", "Recipe", "Model", "Games", "Log loss"], supplement)
                        if supplement else "Supplementary results are tracked in the scope table.")
    extras = []
    for label, first, second, title in (
        ("travel_ablation", "with_travel", "no_travel", "City-coordinate travel"),
        ("player_history", "previous_game", "current_game", "Player participation"),
        ("pandemic_sensitivity", "all_seasons", "exclude_2019_2020", "Pandemic-year sensitivity"),
    ):
        part = scores.loc[scores.experiment.eq(label)].set_index("recipe")
        if {first, second}.issubset(part.index):
            a, b = part.loc[first], part.loc[second]
            extras.append(f"**{title}.** {first.replace('_', ' ')} had log loss {a.log_loss:.4f} "
                          f"and {second.replace('_', ' ')} had {b.log_loss:.4f} across {a.n_games:,} test games.")
    if (root / "schedule_wins.csv").is_file():
        wins = _read(root, "schedule_wins")
        if not wins.empty:
            drift = wins.groupby("season_id").schedule_wins.sum().abs().max()
            extras.append(f"The scenario produced {len(wins)} team-season estimates from "
                          f"{int(wins.groupby('season_id').eligible_test_games.first().sum()):,} eligible games. "
                          f"Estimated shifts ranged from {wins.schedule_wins.min():+.2f} to "
                          f"{wins.schedule_wins.max():+.2f} wins. The largest absolute league imbalance was "
                          f"{drift:.1e} wins. Uncertainty uses {int(wins.bootstrap_fits.min())} training block refits "
                          "while holding the evaluated schedule and reference profile fixed.")
    if (root / "pca_summary.csv").is_file():
        pca = _read(root, "pca_summary").iloc[0]
        explained = pca.pc1_variance + pca.pc2_variance
        extras.append(f"The training-fitted two-component PCA preserved {explained:.1%} of variance. "
                      f"The exploratory cluster solution had silhouette {pca.silhouette_training:.3f}. "
                      "These summaries describe the training team-seasons.")
    supplemental_text = "\n\n".join(extras)
    shared = sim.loc["shared_weekly_shocks"]
    independent = sim.loc["independent"]
    swap = retro.query('model == "logistic"') if "model" in retro else retro
    fraction_text = ""
    if "swapped_fraction" in swap and swap.swapped_fraction.notna().any():
        fraction_text = f" The achieved exchange fraction ranged from {swap.swapped_fraction.min():.1%} to {swap.swapped_fraction.max():.1%}."
    result = f"""# Information leakage in NBA win probability forecasts

Vansh Verma · Working paper, December 2026

Not yet peer reviewed.

## Abstract

We audit how the information cutoff changes apparent skill in pregame NBA win probabilities. We use {n_games:,} NBA regular-season games from {sources.season.iloc[0]} to {sources.season.iloc[-1]} and fit logistic regression and histogram gradient boosting. The controlled evaluation reuses {int(h['H1'].n_games):,} held-out games across five seasons while varying whether two season aggregates contain the target game, later games, or both. Adding the target game alone reduced logistic log loss by {fit.loc['current_without_later', 'estimate']:.4f} nats per game. Using full-season aggregates reduced log loss by {h['H1'].estimate:.4f} (adjusted interval {h['H1'].lower_adjusted:.4f} to {h['H1'].upper_adjusted:.4f}). A same-size retrospective training exchange showed a much smaller gain of {h['H2'].estimate:.5f}. Boosted trees gained {h['H3'].estimate:.4f} more than logistic in the full-season recipe. These effects quantify the specified violations and show why their mechanism and denominator matter.

## 1. Question and contribution

Forecasts should be judged using information available when a decision would be made. A single score gap between a shuffled split and a chronological split can blend changes in season composition, model training, and feature availability. We ask two narrower questions. Which timing violations change scores when the target games and training pools match? How much does one specified substitution of later training games change performance when the targets and training count match?

Horvat et al. compared validation choices in basketball prediction. Yuan et al. documented contamination from post-tournament information. We extend this line of work through a four-recipe NBA comparison on common forecast targets, paired loss analysis, phase and ranking checks, and executable checks of feature timing. The comparison addresses the specified recipes and NBA seasons. Broader novelty and generalization remain questions. [Horvat et al.](https://www.mdpi.com/2073-8994/12/3/431), [Yuan et al.](https://www.lukebornn.com/papers/yuan_jqas_2014.pdf), [Kapoor and Narayanan](https://arxiv.org/abs/2207.07048).

## 2. Data and feature timing

The unit of analysis is one game. Two NBA team records are paired by game ID; the outcome is one if the designated home team wins. The 2019–20 and 2020–21 counts are 1,059 and 1,080. Each of the ten other seasons contains 1,230 games. Ten neutral-site matchups in the two latest seasons list both teams as away in the team logs. Official box scores identify the designated home team. Known neutral games omit the Elo home adjustment. Venue identities matched {n_venues:,} game records and the data coverage table shows which seasons still have gaps.

Pregame strength inputs are home-minus-away differences in Elo, recent win rate, season win rate and mean scoring margin. Rest, back-to-back status, and four-in-six workload are encoded on both sides. Form and Elo update after each game. Historical outcome features use strictly earlier NBA dates, with an Elo rating of 1500 at initialization, K of 20, designated home advantage of 65 Elo points at non-neutral venues, and 75% carryover of deviations between seasons. A two-game prior at a 0.5 win rate and zero mean margin applies to all four aggregate recipes.

Only the inputs to the two season aggregates change in the controlled experiment. The target-game recipe includes its own score and result; the later-game recipe excludes that game while including later results in the same season. The full-season recipe admits both sources. Each recipe has its own fit, while the model family, selected hyperparameters and split stay fixed. Mutation and prefix checks test that current and future outcomes leave strict features unchanged.

## 3. Validation and inference

P1 is a random 80/20 holdout stratified by season. P2 augments P1's pregame inputs with full-season aggregates on the same split. P3 is the dedicated 2025–26 chronological evaluation. P4 uses expanding training windows for five test seasons beginning in 2021–22. P3 reuses the last P4 fold. Models choose settings on the newest allowed training season with training-only preprocessing and log-loss selection. The earlier evaluation and final chronological phase ran separately after the analysis, checks and test IDs were frozen (commit `{freeze['code_commit_before_scoring'][:10]}`). The retrospective random protocols deliberately include final-season data in their allowed training rows.

The retrospective audit excludes the entire target season from training row selection. It exchanges earlier games for games from the following season while holding the total count fixed. Ten fixed draw seeds share targets and configurations within each season.{fraction_text} Later training features can also reflect outcomes from the target season. The estimate therefore applies to the complete specified exchange, including that information path.

We use natural log loss for formal hypotheses and Brier score and accuracy for corroboration. The main intervals resample paired 14-day circular blocks within each fixed test season and condition on the fitted models. Table 1 uses the prespecified Bonferroni-adjusted 98.33% intervals. We also inspect block lengths of 7 and 28 days, equal-season weighting, and individual-game and calendar-week resampling. Supplemental Diebold–Mariano-style comparisons use daily mean loss differences with a calendar-time variance estimate.

## 4. Results

Table 1. Planned effects in nats per game. Positive values indicate lower apparent loss for the relevant contaminated recipe or procedure. For H2, the upper confidence limit is judged against 0.01.

{_table(["Hypothesis", "Test games", "Effect [adjusted interval]", "Decision"], effect_rows)}

**Target-game inclusion dominated in this implementation.** Without later games in the aggregate, adding the current game reduced logistic log loss by {_effect(fit.loc['current_without_later'])}. Adding later games without the current game reduced it by {_effect(fit.loc['later_without_current'])}. When the current game was already included, adding later games changed the gain by {_effect(fit.loc['later_with_current'])}. This interaction is consistent with the target game's contribution being diluted in a larger aggregate. The experiment also changes sample counts and the information about team strength, so the loss pattern does not isolate a single causal mechanism.

![Figure 1. Lower means better probability predictions under the given recipe.](figure-1-recipes.png)

{_table(["Four recipes", "Logistic loss", "Boosted loss", "Logistic Brier", "Boosted Brier"], recipe_rows)}

The target-only logistic gain was {phase_gain['early']:.4f} in early games and {phase_gain['late']:.4f} in late games under the planned date-rank phases. Point-estimate model ranks reversed relative to the strict recipe in {len(season_reverse)} season/recipe entries and {len(phase_reverse)} season/phase/recipe entries. These counts describe comparisons and do not establish directional certainty for each reversal. The pooled strict forward logistic model had log loss {logistics.log_loss:.4f}, Brier {logistics.brier:.4f}, and accuracy {logistics.accuracy:.1%}. On the separate 2025–26 chronological test its log loss was {final.log_loss:.4f}, Brier {final.brier:.4f}, and accuracy {final.accuracy:.1%}.

![Figure 2. Reliability by probability bin. See the generated calibration table for bin counts.](figure-2-calibration.png)

For logistic regression the random strict, random contaminated, and rolling strict losses were {p1.log_loss:.4f}, {p2.log_loss:.4f}, and {logistics.log_loss:.4f}. The random-versus-rolling comparison changes the training pool and test games together. Our controlled audit answers a narrower question with identical evaluation targets. H2's adjusted upper limit is {h['H2'].upper_adjusted:+.5f}, relative to the predeclared 0.01 margin. The near-zero estimate does not show that arbitrary retrospective fits are safe.

![Figure 3. Ordinary paired 95% intervals by season.](figure-3-seasons.png)

## 5. Robustness and supplementary analyses

{_table(["Paired forecast comparison", "Games", "Loss difference", "95% interval", "DM p"], summary_rows)}

The sign convention in this table is first model minus second model. Lower loss is better. These tests supplement the controlled estimates. The schedule and travel comparisons share eligible test games within each pair. Where available, the model comparison appendix tracks the wider model families, sensitivity runs, probability diagnostics and exploratory analyses.

{supplemental_text}

{status_table}

The schedule-win calculation changes a model input profile and aggregates probability shifts over a fixed set of observed matchups. A team's change depends on the reference profile and missing-venue coverage. Equal and opposite changes for the two opponents make the league total zero by construction. Player participation in the previous game is a proxy for availability and current participation is a diagnostic leak.

## 6. Limitations and next research step

The research estimates are specific to a league, a set of season-derived features and model families, and the tested information recipes. A larger historical sample can make team strength estimates more stable, even when some of that sample is unavailable at prediction time. The matched-size exchange tests one retrospective data policy and does not isolate every effect of random splitting. Models do not use reconstructed time-stamped lineups or injury reports, and the data record historical scores rather than a versioned snapshot of everything known before tipoff.

The bootstrap simulation shows why dependence matters. In 200 simulated series with weekly shocks, nominal 95% intervals covered the true rate in {shared.games:.1%} of runs for game resampling, {shared.weeks:.1%} for weeks and {shared.blocks:.1%} for 14-day blocks. Under independent toy outcomes the coverages were {independent.games:.1%}, {independent.weeks:.1%}, and {independent.blocks:.1%}. The simulation shows undercoverage in some settings. It cannot establish empirical interval coverage for NBA seasons. We retain the prespecified estimator.

A strong follow-up would vary the timing of plausible partial lookahead, such as a delayed update or a short future window, while holding the feature sample count fixed. That would help separate improved estimation of team strength from direct outcome inclusion. Validate the mechanism on an additional period or league before making broader claims.

## 7. Reproduction and contributions

The workspace includes the dated analysis plan, source manifests, a frozen dependency environment, split IDs, executable tests of the time boundary, predictions and derived reports. The offline tests use synthetic examples and the reproduction command is `make draft`. Raw licensed-source responses remain local. This study was developed collaboratively with AI assistance. Vansh Verma chose to pursue the research question, set project goals, requested methodological and execution checks, and directed revisions. ChatGPT contributed to research planning, code and tests, data-source investigation, and manuscript drafting and revision. Claude provided an additional AI-assisted review and suggested follow-up checks.

## Appendix A. Original evaluation protocols

These summary scores measure each complete evaluation procedure. The underlying tables include intervals and scores for each test season.

{_table(["Protocol", "Model", "Games", "Log loss", "Brier", "Accuracy"], protocol_rows)}

## Appendix B. Calibration and additional experiments

{_table(["Model", "Intercept", "Slope", "Reliability", "Resolution", "Uncertainty"], calibration_rows)}

Brier decomposition uses ten equal-width bins and the binned score. Binning can differ from the unbinned Brier loss. Calibration bin counts, bin widths, score differences, and season-level summaries are in the result tables.

{supplement_table}

## References

""" + "\n\n".join(citations) + "\n"
    return result


def _pdf(markdown, directory, *, filename="research-draft-v1.pdf",
         footer_text="NBA Forecast Evaluation / Working paper, December 2026"):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    ink, accent, soft = colors.HexColor("#23343e"), colors.HexColor("#245e76"), colors.HexColor("#eaf1f3")
    fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for name, suffix in (("StudySans", ""), ("StudySansBold", "-Bold"),
                         ("StudySansItalic", "-Oblique")):
        pdfmetrics.registerFont(TTFont(name, str(fonts / f"DejaVuSans{suffix}.ttf")))
    pdfmetrics.registerFontFamily("StudySans", normal="StudySans", bold="StudySansBold",
                                  italic="StudySansItalic", boldItalic="StudySansBold")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("StudyTitle", fontName="StudySansBold", fontSize=24, leading=28,
                              spaceAfter=9, textColor=ink))
    styles.add(ParagraphStyle("Section", fontName="StudySansBold", fontSize=12, leading=15,
                              spaceBefore=12, spaceAfter=5, textColor=accent, keepWithNext=True))
    styles.add(ParagraphStyle("StudyBody", fontName="StudySans", fontSize=9.4, leading=13.5,
                              spaceAfter=6, textColor=ink))
    styles.add(ParagraphStyle("Caption", fontName="StudySansItalic", fontSize=8, leading=10,
                              textColor=ink, spaceAfter=8, alignment=TA_CENTER))
    styles.add(ParagraphStyle("Cell", fontName="StudySans", fontSize=7.7, leading=10, textColor=ink))
    styles.add(ParagraphStyle("CellHeader", parent=styles["Cell"], fontName="StudySansBold",
                              textColor=colors.white))

    def markup(text):
        text = escape(text)
        text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2" color="#245e76">\1</a>', text)
        text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
        return re.sub(r"`([^`]+)`", r"<font name='Courier'>\1</font>", text)

    def table(lines):
        cells = [[part.strip() for part in line.strip("|").split("|")] for line in lines]
        cells = [row for row in cells if not all(re.fullmatch("-+", cell) for cell in row)]
        widths = [1] * len(cells[0])
        if cells[0][-1] == "Evidence or limitation":
            widths = [1.05, .8, 2.85]
        if cells[0][0] == "Paired forecast comparison":
            widths = [1.85, .55, .9, 1.25, .55]
        if cells[0][0] == "Hypothesis":
            widths = [.75, .75, 2.35, .85]
        if cells[0][0] == "Tested claim":
            widths = [1.56, .65, .87, 1.40, 1.40, .83]
        if cells[0][0] == "Strict chronological model":
            widths = [1.7, 1, .9, .9, 1.15]
        values = [[Paragraph(markup(value), styles["CellHeader" if i == 0 else "Cell"])
                   for value in row] for i, row in enumerate(cells)]
        layout = Table(values, colWidths=[456 * w/sum(widths) for w in widths], repeatRows=1, hAlign="LEFT")
        layout.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, -1), "StudySans"),
            ("BACKGROUND", (0, 0), (-1, 0), accent),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, soft]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LINEBELOW", (0, -1), (-1, -1), .4, colors.HexColor("#b3c7ce")),
        ]))
        return layout

    story, pending = [], []

    def flush():
        if pending:
            story.extend([table(pending), Spacer(1, 7)])
            pending.clear()

    for line in markdown.splitlines():
        if line.startswith("|"):
            pending.append(line)
            continue
        flush()
        if not line:
            continue
        if line == "<!-- pagebreak -->":
            story.append(PageBreak())
        elif line.startswith("# "):
            story.append(Paragraph(markup(line[2:]), styles["StudyTitle"]))
        elif line.startswith("## "):
            story.append(Paragraph(markup(line[3:]), styles["Section"]))
        elif line.startswith("!["):
            alt, path = re.fullmatch(r"!\[([^\]]+)\]\(([^)]+)\)", line).groups()
            source = str(directory / path)
            width, height = ImageReader(source).getSize()
            image = Image(source, width=6.2*inch, height=6.2*inch*height/width)
            story.append(KeepTogether([image, Paragraph(markup(alt), styles["Caption"])]))
        else:
            story.append(Paragraph(markup(line), styles["StudyBody"]))
    flush()

    def footer(canvas, document):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#ccd9dc"))
        canvas.line(72, 43, 540, 43)
        canvas.setFillColor(accent)
        canvas.setFont("StudySans", 8)
        canvas.drawString(72, 29, footer_text)
        canvas.drawRightString(540, 29, str(document.page))
        canvas.restoreState()

    doc = SimpleDocTemplate(str(directory / filename), topMargin=53, bottomMargin=57,
                            leftMargin=72, rightMargin=72, title="Information leakage in NBA win probability forecasts",
                            author="Vansh Verma", pageCompression=1,
                            initialFontName="StudySans")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def build_report(output_dir, report_dir):
    """Produce a single editable manuscript and matching PDF."""
    root, directory = Path(output_dir), Path(report_dir)
    directory.mkdir(parents=True, exist_ok=True)
    _figures(_read(root, "scores"), _read(root, "calibration"), _read(root, "factorial_by_season"), directory)
    markdown = _manuscript(root)
    (directory / "research-draft-v1.md").write_text(markdown, encoding="utf-8")
    _pdf(markdown, directory)
    print(f"Draft manuscript and PDF in {directory}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("report_dir", type=Path)
    args = parser.parse_args()
    build_report(args.output_dir, args.report_dir)
