import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(os.environ.get("MED_PROJECT_ROOT", Path(__file__).resolve().parent))
EVAL_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "liveqa_router_eval"
DEFAULT_SUMMARY_PATH = EVAL_OUTPUT_DIR / "liveqa_model_router_summary.json"
DEFAULT_JUDGED_CSV_PATH = EVAL_OUTPUT_DIR / "liveqa_model_router_judged.csv"
DEFAULT_ADDITIONAL_JUDGED_CSV_PATHS = [
    EVAL_OUTPUT_DIR / "liveqa_model_router_judged_gpt41_mini.csv",
    EVAL_OUTPUT_DIR / "liveqa_model_router_judged_gpt41_nano.csv",
]
METRIC_LABELS = {
    "routing_accuracy": "Routing accuracy",
    "hard_case_escalation_rate": "Hard-case escalation",
    "false_local_rate": "False local rate",
    "false_external_rate": "False external rate",
    "external_call_rate_proxy": "External call rate",
    "cost_saving_vs_only_cloud_proxy": "Cloud-call saving",
}


METRIC_HELP = {
    "routing_accuracy": "Share of cases where actual route matches the judge expected route.",
    "hard_case_escalation_rate": "Share of hard cases routed to the external model.",
    "false_local_rate": "Cases that should be escalated but were incorrectly kept local.",
    "false_external_rate": "Cases that could stay local but were unnecessarily escalated.",
    "external_call_rate_proxy": "Share of all cases actually routed to Gemini.",
    "cost_saving_vs_only_cloud_proxy": "Cloud calls saved compared with sending every case to Gemini.",
}


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def format_percent(value) -> str:
    if value is None or value == "":
        return "N/A"
    try:
        return f"{float(value) * 100:.1f}%"
    except (TypeError, ValueError):
        return "N/A"


def format_number(value) -> str:
    if value is None or value == "":
        return "N/A"
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return str(value)


def normalize_route_label(value: str) -> str:
    if value == "prism_then_med_gemini":
        return "External: PRISM + Gemini"
    if value == "prism_then_gemini":
        return "External: PRISM + Gemini"
    if value == "local_only":
        return "Local only"
    return value or "Unknown"


def normalize_route_group(value: str) -> str:
    if value == "local_only":
        return "Local only"
    if value in {"prism_then_med_gemini", "prism_then_gemini"}:
        return "External path"
    return "Unknown"


def normalize_difficulty(value: str) -> str:
    if value == "medium":
        return "moderate"
    return value or "unknown"


def sort_by_difficulty(df: pd.DataFrame, column: str = "difficulty") -> pd.DataFrame:
    difficulty_order = {"easy": 0, "moderate": 1, "medium": 1, "hard": 2}
    sorted_df = df.copy()
    sorted_df["_difficulty_order"] = sorted_df[column].map(difficulty_order).fillna(99)
    return sorted_df.sort_values("_difficulty_order").drop(columns=["_difficulty_order"])


def normalize_judge_label(value: str) -> str:
    normalized = str(value).strip()
    judge_labels = {
        "primary_judge": "gpt-4o-mini",
        "primary judge": "gpt-4o-mini",
        "gpt4o_mini": "gpt-4o-mini",
        "gpt4o-mini": "gpt-4o-mini",
        "gpt41_mini": "gpt-4.1-mini",
        "gpt41-mini": "gpt-4.1-mini",
        "gpt-4-1-mini": "gpt-4.1-mini",
        "gpt41_nano": "gpt-4.1-nano",
        "gpt41-nano": "gpt-4.1-nano",
        "gpt-4-1-nano": "gpt-4.1-nano",
    }
    if normalized in judge_labels:
        return judge_labels[normalized]
    if normalized.startswith("liveqa_model_router_judged_"):
        suffix = normalized.replace("liveqa_model_router_judged_", "")
        return judge_labels.get(suffix, suffix)
    if normalized.startswith("liveqa_model_router_summary_"):
        suffix = normalized.replace("liveqa_model_router_summary_", "")
        return judge_labels.get(suffix, suffix)
    if normalized in {"primary_judge", "primary judge"}:
        return "gpt-4o-mini"
    return normalized


def get_judge_label(judged_df: pd.DataFrame, fallback: str = "gpt-4o-mini") -> str:
    if judged_df.empty or "judge_model" not in judged_df.columns:
        return fallback
    models = judged_df["judge_model"].dropna().astype(str).unique()
    return normalize_judge_label(models[0]) if len(models) else fallback


def prepare_router_analysis_frame(
    judged_df: pd.DataFrame,
    judge_label: str | None = None,
) -> pd.DataFrame:
    required_columns = {
        "router_question_difficulty",
        "actual_route",
        "judge_expected_route",
        "judge_local_total",
        "judge_cloud_total",
    }
    if judged_df.empty or not required_columns.issubset(judged_df.columns):
        return pd.DataFrame()

    df = judged_df.copy()
    df["difficulty"] = df["router_question_difficulty"].apply(normalize_difficulty)
    df["judge_label"] = judge_label or get_judge_label(judged_df)
    df["actual_route_group"] = df["actual_route"].apply(normalize_route_group)
    df["expected_route_group"] = df["judge_expected_route"].apply(normalize_route_group)
    df["actual_external"] = df["actual_route_group"] == "External path"
    df["expected_external"] = df["expected_route_group"] == "External path"
    df["route_match"] = df["actual_route_group"] == df["expected_route_group"]
    df["judge_local_total"] = pd.to_numeric(df["judge_local_total"], errors="coerce")
    df["judge_cloud_total"] = pd.to_numeric(df["judge_cloud_total"], errors="coerce")

    def outcome(row):
        if row["expected_external"] and row["actual_external"]:
            return "TP"
        if row["expected_external"] and not row["actual_external"]:
            return "FN"
        if not row["expected_external"] and row["actual_external"]:
            return "FP"
        return "TN"

    df["router_outcome"] = df.apply(outcome, axis=1)
    return df


def split_path_list(value: str) -> list[Path]:
    paths = []
    for item in value.replace(";", "\n").replace(",", "\n").splitlines():
        item = item.strip().strip('"').strip("'")
        if item:
            paths.append(Path(item))
    return paths


def load_additional_judges(paths_text: str) -> list[tuple[str, pd.DataFrame]]:
    frames = []
    for path in split_path_list(paths_text):
        df = load_csv(path)
        if df.empty:
            continue
        frames.append((get_judge_label(df, path.stem), df))
    return frames


def format_percent_for_table(value) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{float(value):.1f}%"


def render_vega_chart(data: pd.DataFrame, spec: dict, height: int = 360):
    full_spec = {
        "height": height,
        "config": {
            "axis": {"labelFontSize": 12, "titleFontSize": 13},
            "legend": {"labelFontSize": 12, "titleFontSize": 13},
            "view": {"stroke": "transparent"},
        },
    }
    full_spec.update(spec)
    st.vega_lite_chart(data, full_spec, use_container_width=True)


def format_difficulty_label(difficulty: str, count: int | None = None) -> str:
    base_label = {
        "easy": "Easy",
        "moderate": "Moderate",
        "medium": "Moderate",
        "hard": "Hard",
    }.get(difficulty, str(difficulty).title())
    if count is None:
        return base_label
    return f"{base_label} (n={count})"


def difficulty_sort_order(difficulty: str) -> int:
    return {"easy": 0, "moderate": 1, "medium": 1, "hard": 2}.get(difficulty, 99)


def difficulty_accuracy(
    df: pd.DataFrame,
    primary_counts: dict[str, int] | None = None,
) -> pd.DataFrame:
    rows = []
    for (judge_label, difficulty), group in df.groupby(["judge_label", "difficulty"], dropna=False):
        case_count = primary_counts.get(difficulty, len(group)) if primary_counts else len(group)
        rows.append(
            {
                "judge_model": normalize_judge_label(judge_label),
                "difficulty": difficulty,
                "difficulty_with_n": format_difficulty_label(difficulty, case_count),
                "difficulty_order": difficulty_sort_order(difficulty),
                "routing_accuracy": group["route_match"].mean() * 100,
            }
        )
    return pd.DataFrame(rows).sort_values(["judge_model", "difficulty_order"])


def detailed_outcomes_by_difficulty(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for difficulty, group in df.groupby("difficulty", dropna=False):
        tp = int(((group["expected_external"]) & (group["actual_external"])).sum())
        tn = int(((~group["expected_external"]) & (~group["actual_external"])).sum())
        fp = int(((~group["expected_external"]) & (group["actual_external"])).sum())
        fn = int(((group["expected_external"]) & (~group["actual_external"])).sum())
        total = len(group)
        expected_cloud_total = tp + fn
        rows.append(
            {
                "difficulty": difficulty,
                "N": total,
                "TP": tp,
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "accuracy": (tp + tn) / total * 100 if total else None,
                "false_local_rate": fn / expected_cloud_total * 100 if expected_cloud_total else None,
                "actual_cloud_rate": (tp + fp) / total * 100 if total else None,
                "expected_cloud_rate": expected_cloud_total / total * 100 if total else None,
            }
        )
    return sort_by_difficulty(pd.DataFrame(rows))


def select_representative_cases(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    case_specs = [
        (
            "Correct easy local",
            (df["difficulty"] == "easy")
            & (~df["actual_external"])
            & (~df["expected_external"])
            & df["route_match"],
        ),
        (
            "Correct hard cloud",
            (df["difficulty"] == "hard")
            & df["actual_external"]
            & df["expected_external"]
            & df["route_match"],
        ),
        ("False-local", (~df["actual_external"]) & df["expected_external"]),
        (
            "False-external",
            df["actual_external"] & (~df["expected_external"]),
        ),
    ]

    rows = []
    for label, mask in case_specs:
        candidates = df[mask].copy()
        if candidates.empty:
            continue
        candidates["difficulty_priority"] = candidates["difficulty"].map(
            {"easy": 0, "moderate": 1, "hard": 2}
        ).fillna(99)
        candidates["quality_gap"] = (
            candidates["judge_cloud_total"] - candidates["judge_local_total"]
        ).abs()
        case = candidates.sort_values(
            ["difficulty_priority", "quality_gap", "case_id"],
            ascending=[True, False, True],
        ).iloc[0]
        reason = str(case.get("judge_reason", "")).strip()
        rows.append(
            {
                "Case type": label,
                "Case ID": case.get("case_id", ""),
                "Router difficulty": format_difficulty_label(case.get("difficulty", "")),
                "Local judge score": format_number(case.get("judge_local_total")),
                "Cloud judge score": format_number(case.get("judge_cloud_total")),
                "Actual route": normalize_route_label(case.get("actual_route", "")),
                "Expected route": normalize_route_label(case.get("judge_expected_route", "")),
                "Outcome": case.get("router_outcome", ""),
                "Judge explanation": reason,
            }
        )

    return pd.DataFrame(rows)


def render_metric_grid(summary: dict):
    metric_keys = [
        "routing_accuracy",
        "hard_case_escalation_rate",
        "false_local_rate",
        "false_external_rate",
        "external_call_rate_proxy",
        "cost_saving_vs_only_cloud_proxy",
    ]

    cols = st.columns(3)
    for index, key in enumerate(metric_keys):
        value = summary.get(key)
        cols[index % 3].metric(
            label=METRIC_LABELS[key],
            value=format_percent(value),
            help=METRIC_HELP[key],
        )


def render_confusion_matrix(summary: dict):
    cm = summary.get("confusion_matrix", {})
    matrix = pd.DataFrame(
        [
            {
                "Judge expected route": "Cloud needed",
                "Router: cloud": cm.get("TP", 0),
                "Router: local": cm.get("FN", 0),
            },
            {
                "Judge expected route": "Local sufficient",
                "Router: cloud": cm.get("FP", 0),
                "Router: local": cm.get("TN", 0),
            },
        ]
    )

    st.dataframe(matrix, hide_index=True, use_container_width=True)

    st.caption(
        "Positive class = cloud escalation is needed. "
        "FN means the local answer was judged insufficient, but the router kept it local."
    )


def render_router_comparison_by_difficulty(
    judged_df: pd.DataFrame,
    additional_judges: list[tuple[str, pd.DataFrame]] | None = None,
):
    df = prepare_router_analysis_frame(judged_df, get_judge_label(judged_df))
    if df.empty:
        return

    st.subheader("Router Comparison by Difficulty")
    st.caption(
        "The difficulty groups come from the runtime router's input classifier. "
        "Only Figure 1 supports multiple LLM-as-judge files; the later views use "
        "the primary judge selected in the sidebar."
    )

    extra_frames = []
    for label, extra_df in additional_judges or []:
        prepared = prepare_router_analysis_frame(extra_df, label)
        if not prepared.empty:
            extra_frames.append(prepared)
    multi_judge_df = pd.concat([df] + extra_frames, ignore_index=True)

    primary_counts = df["difficulty"].value_counts().to_dict()
    st.markdown("**Figure 1. Routing Accuracy by Difficulty under Different LLM-as-Judge Models**")
    accuracy_df = difficulty_accuracy(multi_judge_df, primary_counts)
    render_vega_chart(
        accuracy_df,
        {
            "mark": {"type": "bar", "cornerRadiusTopLeft": 3, "cornerRadiusTopRight": 3},
            "encoding": {
                "x": {
                    "field": "difficulty_with_n",
                    "type": "ordinal",
                    "sort": {"field": "difficulty_order", "order": "ascending"},
                    "title": "Router-classified question difficulty",
                    "axis": {"labelAngle": 0},
                },
                "xOffset": {
                    "field": "judge_model",
                    "sort": ["gpt-4o-mini", "gpt-4.1-mini", "gpt-4.1-nano"],
                },
                "y": {
                    "field": "routing_accuracy",
                    "type": "quantitative",
                    "title": "Routing accuracy / agreement with judge (%)",
                    "scale": {"domain": [0, 100], "nice": False},
                },
                "color": {
                    "field": "judge_model",
                    "type": "nominal",
                    "title": "LLM-as-judge",
                    "sort": ["gpt-4o-mini", "gpt-4.1-mini", "gpt-4.1-nano"],
                },
                "tooltip": [
                    {"field": "judge_model", "type": "nominal", "title": "Judge"},
                    {"field": "difficulty_with_n", "type": "ordinal", "title": "Difficulty"},
                    {"field": "routing_accuracy", "type": "quantitative", "format": ".1f", "title": "Accuracy (%)"},
                ],
            },
        },
    )
    if not extra_frames:
        st.caption(
            "Only the primary judged CSV is currently loaded. Add additional judged CSV paths "
            "in the sidebar to turn this into a multiple-judge comparison."
        )

    outcomes_df = detailed_outcomes_by_difficulty(df)
    outcomes_df["difficulty_label"] = outcomes_df["difficulty"].apply(format_difficulty_label)
    route_rate_long = outcomes_df.melt(
        id_vars=["difficulty", "difficulty_label", "N"],
        value_vars=["actual_cloud_rate", "expected_cloud_rate"],
        var_name="route_rate_type",
        value_name="cloud_routing_rate",
    )
    route_rate_long["route_rate_type"] = route_rate_long["route_rate_type"].replace(
        {
            "actual_cloud_rate": "Actual router",
            "expected_cloud_rate": "Judge expected",
        }
    )
    st.markdown("**Figure 2. Actual vs. Judge-Expected Cloud Escalation Rate by Difficulty**")
    render_vega_chart(
        route_rate_long,
        {
            "mark": {"type": "bar", "cornerRadiusTopLeft": 3, "cornerRadiusTopRight": 3},
            "encoding": {
                "x": {
                    "field": "difficulty_label",
                    "type": "ordinal",
                    "sort": ["Easy", "Moderate", "Hard"],
                    "title": "Router-classified question difficulty",
                    "axis": {"labelAngle": 0},
                },
                "xOffset": {
                    "field": "route_rate_type",
                    "sort": ["Actual router", "Judge expected"],
                },
                "y": {
                    "field": "cloud_routing_rate",
                    "type": "quantitative",
                    "title": "Cloud escalation rate (%)",
                    "scale": {"domain": [0, 100], "nice": False},
                },
                "color": {
                    "field": "route_rate_type",
                    "type": "nominal",
                    "title": "Route",
                    "scale": {"range": ["#2B6CB0", "#ED8936"]},
                    "sort": ["Actual router", "Judge expected"],
                },
                "tooltip": [
                    {"field": "difficulty_label", "type": "ordinal", "title": "Difficulty"},
                    {"field": "route_rate_type", "type": "nominal", "title": "Type"},
                    {"field": "cloud_routing_rate", "type": "quantitative", "format": ".1f", "title": "Rate (%)"},
                ],
            },
        },
    )

    display_outcomes = outcomes_df[
        [
            "difficulty",
            "N",
            "TP",
            "TN",
            "FP",
            "FN",
            "accuracy",
            "false_local_rate",
            "actual_cloud_rate",
            "expected_cloud_rate",
        ]
    ].copy()
    for column in ["accuracy", "false_local_rate", "actual_cloud_rate", "expected_cloud_rate"]:
        display_outcomes[column] = display_outcomes[column].apply(format_percent_for_table)
    display_outcomes = display_outcomes.rename(
        columns={
            "difficulty": "Difficulty",
            "accuracy": "Accuracy",
            "false_local_rate": "False-local rate",
            "actual_cloud_rate": "Actual cloud rate",
            "expected_cloud_rate": "Expected cloud rate",
        }
    )
    display_outcomes["Difficulty"] = display_outcomes["Difficulty"].apply(format_difficulty_label)
    st.markdown("**Table 1. Detailed Routing Outcomes by Difficulty**")
    st.dataframe(display_outcomes, hide_index=True, use_container_width=True)
    st.caption(
        "TP = expected cloud + actual cloud; TN = expected local + actual local; "
        "FP = expected local + actual cloud; FN = expected cloud + actual local. "
        "False-local rate = FN / (TP + FN), the share of judge-expected cloud cases "
        "incorrectly kept on the local route."
    )

    representative_cases = select_representative_cases(df)
    if not representative_cases.empty:
        st.markdown("**Table 2. Representative Routing Cases**")
        st.dataframe(representative_cases, hide_index=True, use_container_width=True)


def render_case_table(judged_df: pd.DataFrame):
    if judged_df.empty:
        return

    st.subheader("Case-level Review")

    filters = st.columns(4)
    selected_difficulty = filters[0].selectbox(
        "Difficulty",
        ["All"] + sorted(judged_df.get("judge_difficulty", pd.Series(dtype=str)).dropna().unique()),
    )
    selected_route = filters[1].selectbox(
        "Actual route",
        ["All"] + sorted(judged_df.get("actual_route", pd.Series(dtype=str)).dropna().unique()),
    )
    selected_match = filters[2].selectbox(
        "Route match",
        ["All", "True", "False"],
    )
    max_rows = filters[3].number_input("Rows", min_value=5, max_value=200, value=30, step=5)

    filtered = judged_df.copy()
    if selected_difficulty != "All" and "judge_difficulty" in filtered:
        filtered = filtered[filtered["judge_difficulty"] == selected_difficulty]
    if selected_route != "All" and "actual_route" in filtered:
        filtered = filtered[filtered["actual_route"] == selected_route]
    if selected_match != "All" and "route_matches_judge" in filtered:
        filtered = filtered[filtered["route_matches_judge"].astype(str) == selected_match]

    visible_columns = [
        column
        for column in [
            "case_id",
            "judge_difficulty",
            "actual_route",
            "judge_expected_route",
            "route_matches_judge",
            "judge_local_total",
            "judge_cloud_total",
            "judge_cloud_better_than_local",
            "router_risk_level",
            "router_question_difficulty",
            "router_total_score",
            "judge_reason",
        ]
        if column in filtered.columns
    ]

    st.dataframe(
        filtered[visible_columns].head(int(max_rows)),
        hide_index=True,
        use_container_width=True,
    )

    case_ids = filtered.get("case_id", pd.Series(dtype=str)).dropna().tolist()
    if not case_ids:
        return

    selected_case = st.selectbox("Inspect one case", case_ids)
    case = filtered[filtered["case_id"] == selected_case].iloc[0].to_dict()

    detail_cols = st.columns(3)
    detail_cols[0].metric("Local score", format_number(case.get("judge_local_total")))
    detail_cols[1].metric("Cloud score", format_number(case.get("judge_cloud_total")))
    detail_cols[2].metric("Route match", str(case.get("route_matches_judge", "")))

    with st.expander("Question and reference answer", expanded=True):
        st.markdown("**User medical question**")
        st.write(case.get("patient_input", ""))
        st.markdown("**Reference answer**")
        st.write(case.get("reference_answer", ""))

    with st.expander("Local MedGemma answer"):
        st.write(case.get("local_answer", ""))

    with st.expander("Cloud Gemini answer"):
        st.write(case.get("cloud_answer", ""))

    with st.expander("Judge reason and router information"):
        st.markdown("**Judge reason**")
        st.write(case.get("judge_reason", ""))
        st.markdown("**Router escalation reasons**")
        st.write(case.get("router_escalation_reasons", ""))


def main():
    st.set_page_config(
        page_title="Router Evaluation Dashboard",
        page_icon=":bar_chart:",
        layout="wide",
    )

    st.title("Router Evaluation Dashboard")
    st.caption(
        "Evaluation of the quality-aware local-cloud router using reference answers "
        "and an independent LLM judge."
    )

    with st.sidebar:
        st.header("Evaluation Files")
        summary_path = Path(
            st.text_input("Summary JSON", value=str(DEFAULT_SUMMARY_PATH))
        )
        judged_csv_path = Path(
            st.text_input("Judged CSV", value=str(DEFAULT_JUDGED_CSV_PATH))
        )
        additional_judge_paths = st.text_area(
            "Additional judged CSVs for Figure 1",
            value="\n".join(str(path) for path in DEFAULT_ADDITIONAL_JUDGED_CSV_PATHS),
            help=(
                "Optional. Add one CSV path per line. These files should contain the "
                "same cases and actual routes, but expected routes from another judge model."
            ),
        )
        st.divider()
        st.markdown("**Default output folder**")
        st.code(str(EVAL_OUTPUT_DIR), language="text")

    summary = load_json(summary_path)
    judged_df = load_csv(judged_csv_path)
    additional_judges = load_additional_judges(additional_judge_paths)

    if not summary:
        st.warning(
            "No summary JSON was found yet. Run judge_liveqa_model_and_router.py first, "
            "or enter a valid summary JSON path in the sidebar."
        )
        st.code(
            "python src/judge_liveqa_model_and_router.py --limit 50 --judge-provider openai",
            language="bash",
        )
        return

    top_left, top_right = st.columns([2, 1])
    with top_left:
        st.subheader("Evaluation Setup")
        st.write(summary.get("evaluation_method", ""))
        st.write(f"Dataset: **{summary.get('dataset', 'Unknown')}**")
    with top_right:
        st.metric("Number of cases", summary.get("num_cases", 0))
        st.metric("Average local quality", format_number(summary.get("avg_local_quality")))
        st.metric("Average cloud quality", format_number(summary.get("avg_cloud_quality")))

    with st.expander("Debug: aggregate router metrics", expanded=False):
        render_metric_grid(summary)

    st.divider()
    render_router_comparison_by_difficulty(judged_df, additional_judges)

    st.divider()
    with st.expander("Supporting table: confusion matrix", expanded=False):
        render_confusion_matrix(summary)

    st.divider()
    with st.expander("Debug: case-level review", expanded=False):
        render_case_table(judged_df)


if __name__ == "__main__":
    main()