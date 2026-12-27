"""Computes all metrics from results/runs and writes tables and charts to results/.

  python -m evaluation.report
"""
import json
import math

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from app.config import CONFIGS, RESULTS
from evaluation.judge import HUMAN_FILE, JUDGE_FILE
from evaluation.run_eval import load_questions, read_runs
from evaluation.scoring import abstained, error_type, final_line, is_correct, tool_scores, ungrounded_values

TYPES = ["counting", "lookup", "knowledge", "mixed", "unanswerable"]
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230"


def wilson(successes, n, z=1.96):
    """95% confidence interval of a share; suits small samples."""
    if n == 0:
        return math.nan, math.nan
    p, d = successes / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def score_runs():
    questions = {q["id"]: q for q in load_questions()}
    verdicts = json.loads(JUDGE_FILE.read_text(encoding="utf-8")) if JUDGE_FILE.exists() else {}
    rows = []
    for config, (mode, _) in CONFIGS.items():
        for r in read_runs(RESULTS / "runs" / f"{config}.jsonl"):
            q = questions.get(r["id"])
            if not q:
                continue
            verdict = verdicts.get(f"{config}/{r['id']}", {}) if r["variant"] == 0 else {}
            correct = False if r["error"] else is_correct(q, r["answer"])
            if correct is None and verdict:
                correct = verdict["correct"]
            invented = [] if r["error"] else ungrounded_values(r["question"], r)
            tool = tool_scores(q, r["steps"])
            abstain_q = q["type"] == "unanswerable"
            rows.append(dict(
                config=config, id=r["id"], variant=r["variant"], type=q["type"], question=r["question"],
                answer=r["answer"], correct=correct,
                error=error_type(q, r, correct, mode == "tools", tool),
                # hallucination: an invented value in a wrong answer, or an answer where none is possible
                hallucination=not r["error"] and ((abstain_q and not abstained(r["answer"]))
                                                  or (not abstain_q and correct is not True and not abstained(r["answer"])
                                                      and bool(invented))),
                invented=", ".join(map(str, invented)),
                refused=not abstain_q and abstained(r["answer"]),
                format_ok=final_line(r["answer"]) is not None,
                judge_correct=verdict.get("correct"), faithful=verdict.get("faithful"),
                latency=r["latency"], cost=r["cost"], llm_calls=len(r["llm_calls"]),
                input_tokens=sum(c["input_tokens"] for c in r["llm_calls"]),
                output_tokens=sum(c["output_tokens"] for c in r["llm_calls"]),
                **({k: tool[k] for k in ("calls", "ok_calls", "malformed", "selection", "params", "unnecessary")}
                   if mode == "tools" else {})))
    return pd.DataFrame(rows)


def share(series):
    s = series.dropna()
    return s.astype(float).mean() if len(s) else math.nan


def summarize(df):
    out = {}
    for config, everything in df.groupby("config", sort=False):
        g = everything[everything.variant == 0]
        if g.empty:
            continue
        graded = g.correct.dropna().astype(bool)
        low, high = wilson(graded.sum(), len(graded))
        s = {"questions": len(g), "graded": len(graded), "accuracy": graded.mean(), "ci_low": low, "ci_high": high}
        s |= {f"acc_{t}": share(g[g.type == t].correct) for t in TYPES}
        s |= {"hallucination_rate": g.hallucination.mean(),
              "false_refusal_rate": g[g.type != "unanswerable"].refused.mean(),
              "format_ok_rate": g.format_ok.mean(),
              "judge_correctness": share(g.judge_correct), "faithfulness": share(g.faithful)}
        if CONFIGS[config][0] == "tools":
            calls = g.calls.sum()
            required = g[g.type != "unanswerable"]
            s |= {"tool_selection_accuracy": share(g.selection), "tool_parameter_accuracy": share(g.params),
                  "tool_execution_success": g.ok_calls.sum() / calls if calls else math.nan,
                  "unnecessary_call_rate": required.unnecessary.sum() / max(1, required.calls.sum()),
                  "malformed_call_rate": g.malformed.sum() / calls if calls else math.nan}
            # Robustness: same question in three wordings
            sets = [x.correct.astype(bool) for _, x in everything[everything.id.isin(
                everything[everything.variant == 2].id)].groupby("id") if len(x) == 3 and x.correct.notna().all()]
            if sets:
                s |= {"robustness_questions": len(sets),
                      "all_wordings_correct": sum(x.all() for x in sets) / len(sets),
                      "same_result_all_wordings": sum(x.all() or not x.any() for x in sets) / len(sets)}
        s |= {"latency_avg_s": g.latency.mean(), "latency_p95_s": g.latency.quantile(.95),
              "input_tokens_avg": g.input_tokens.mean(), "output_tokens_avg": g.output_tokens.mean(),
              "llm_calls_avg": g.llm_calls.mean(), "cost_per_1000_queries_usd": g.cost.mean() * 1000}
        out[config] = s
    return pd.DataFrame(out).T


# ---- charts ----------------------------------------------------------------------------------
def _axes(width, height, title, subtitle=""):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})
    fig, ax = plt.subplots(figsize=(width, height), dpi=160, layout="constrained")
    ax.set_title(f"{title}\n", loc="left", fontsize=13, fontweight="bold")
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=MUTED, fontsize=9.5, va="bottom")
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(length=0)
    return fig, ax


def chart_accuracy(s):
    fig, ax = _axes(8, 0.62 * len(s) + 1.5, "Answer accuracy by system", "Line: 95% confidence interval")
    y = range(len(s))[::-1]
    ax.barh(y, s.accuracy * 100, height=.5, color=BLUE)
    ax.hlines(y, s.ci_low * 100, s.ci_high * 100, color=INK, lw=1.3)
    for i, (_, r) in zip(y, s.iterrows()):
        ax.text(r.ci_high * 100 + 1.5, i, f"{r.accuracy:.0%}  (n={r.graded:.0f})", va="center")
    ax.set_yticks(list(y), s.index)
    ax.set(xlim=(0, 118), xticks=range(0, 101, 20), xlabel="Correct answers (%)")
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    fig.savefig(RESULTS / "accuracy.png")
    plt.close(fig)


def chart_types(s):
    data = s[[f"acc_{t}" for t in TYPES]].astype(float) * 100
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    fig, ax = _axes(8, 0.62 * len(s) + 1.7, "Accuracy by question type", "Correct answers (%)")
    ax.pcolormesh(data.to_numpy(), cmap=cmap, vmin=0, vmax=100, edgecolors="white", linewidth=2)
    for i, row in enumerate(data.to_numpy()):
        for j, v in enumerate(row):
            ax.text(j + .5, i + .5, "n/a" if math.isnan(v) else f"{v:.0f}", ha="center", va="center",
                    color="white" if v >= 50 else INK)
    ax.invert_yaxis()
    ax.set_yticks([i + .5 for i in range(len(s))], s.index)
    ax.set_xticks([j + .5 for j in range(len(TYPES))], TYPES)
    fig.savefig(RESULTS / "accuracy_by_type.png")
    plt.close(fig)


def chart_latency(s):
    fig, ax = _axes(8, 0.62 * len(s) + 1.9, "Response time by system",
                    "Seconds per question (log scale), without API limit waits")
    y = list(range(len(s)))[::-1]
    ax.hlines(y, s.latency_avg_s, s.latency_p95_s, color="#c4c4c4", lw=2, zorder=1)
    for column, color, label, dy in (("latency_avg_s", BLUE, "average", .24), ("latency_p95_s", ORANGE, "P95", -.36)):
        ax.scatter(s[column], y, s=70, color=color, edgecolor="white", lw=1.5, label=label, zorder=2)
        for i, v in zip(y, s[column]):
            ax.text(v, i + dy, f"{v:.1f}" if v < 100 else f"{v:.0f}", ha="center", va="center", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(max(s.latency_avg_s.min() / 2, .01), s.latency_p95_s.max() * 2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.tick_params(which="minor", length=0)
    ax.set_ylim(-.7, len(s) - .4)
    ax.set_yticks(y, s.index)
    ax.set_xlabel("Seconds")
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
    fig.savefig(RESULTS / "latency.png")
    plt.close(fig)


# ---- text output -------------------------------------------------------------------------------
def human_agreement():
    if not HUMAN_FILE.exists() or not JUDGE_FILE.exists():
        return ""
    text = HUMAN_FILE.read_text(encoding="utf-8-sig")
    h = pd.read_csv(HUMAN_FILE, sep=";" if text.split("\n")[0].count(";") >= 4 else ",", encoding="utf-8-sig")
    h = h.dropna(subset=[h.columns[-1]])
    if h.empty:
        return "Human check of the judge: not filled in yet (results/human_check.csv)."
    verdicts = json.loads(JUDGE_FILE.read_text(encoding="utf-8"))
    agree = [bool(int(float(v))) == verdicts[k]["correct"] for k, v in zip(h["key"], h[h.columns[-1]]) if k in verdicts]
    return f"Human check of the judge: agreement on {sum(agree)} of {len(agree)} answers."


def to_markdown(s):
    lines = ["| Metric | " + " | ".join(s.index) + " |", "|---" * (len(s) + 1) + "|"]
    for column in s.columns:
        cells = []
        for v in s[column]:
            if pd.isna(v):
                cells.append("–")
            elif column in ("questions", "graded", "robustness_questions"):
                cells.append(f"{v:.0f}")
            elif column.startswith("latency") or column == "llm_calls_avg":
                cells.append(f"{v:.1f}")
            elif column.endswith("tokens_avg"):
                cells.append(f"{v:.0f}")
            elif column.startswith("cost"):
                cells.append(f"${v:.3f}")
            else:
                cells.append(f"{v:.1%}")
        lines.append(f"| {column} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    df = score_runs()
    if df.empty:
        raise SystemExit("No runs yet. Start with: python -m evaluation.run_eval tools-3b")
    summary = summarize(df)
    df.to_csv(RESULTS / "details.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(RESULTS / "summary.csv", index_label="config")
    for chart in (chart_accuracy, chart_types, chart_latency):
        chart(summary)
    first = df[df.variant == 0]
    errors = first[first.error != "correct"].groupby(["error", "config"]).size().unstack(fill_value=0)
    errors = errors.reindex(columns=summary.index, fill_value=0)
    notes = [human_agreement()]
    waiting = int(first.correct.isna().sum())
    if waiting:
        notes.append(f"{waiting} answers still need the judge and are left out of accuracy: python -m evaluation.judge")
    if summary.questions.nunique() > 1:
        notes.append("Warning: the systems did not answer the same number of questions, so compare with care.")
    error_table = ["| Error type | " + " | ".join(errors.columns) + " |", "|---" * (len(errors.columns) + 1) + "|"]
    error_table += [f"| {name} | " + " | ".join(map(str, row)) + " |" for name, row in
                    zip(errors.index, errors.to_numpy())]
    text = "\n\n".join(["# Evaluation results", to_markdown(summary), "## Errors by type", "\n".join(error_table),
                        *[n for n in notes if n],
                        "Costs are estimates from token counts and list prices; the project itself used free tiers and "
                        "local models."]) + "\n"
    (RESULTS / "results.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
