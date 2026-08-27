import json
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(
    os.environ.get(
        "MED_PROJECT_ROOT",
        Path(__file__).resolve().parent
    )
)
DEFAULT_EVAL_DIR = PROJECT_ROOT / "outputs" / "liveqa_prism_eval"
DEFAULT_SUMMARY_PATH = DEFAULT_EVAL_DIR / "liveqa_prism_eval_summary.json"
DEFAULT_RESULTS_PATH = DEFAULT_EVAL_DIR / "liveqa_prism_eval_results.csv"
DEFAULT_ABLATION_SUMMARY_PATHS = {
    "PRISM-only": PROJECT_ROOT
    / "outputs"
    / "liveqa_prism_eval_ablation"
    / "prism_only"
    / "liveqa_prism_eval_summary.json",
    "Regex-only": PROJECT_ROOT
    / "outputs"
    / "liveqa_prism_eval_ablation"
    / "regex_only"
    / "liveqa_prism_eval_summary.json",
    "Combined": PROJECT_ROOT
    / "outputs"
    / "liveqa_prism_eval_ablation"
    / "combined"
    / "liveqa_prism_eval_summary.json",
}


st.set_page_config(
    page_title="PRISM Privacy Evaluation",
    page_icon="",
    layout="wide",
)


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def parse_json_cell(value, default=None):
    if default is None:
        default = []
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return default
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(str(value))
    except Exception:
        return default


def to_int(value, default=0):
    try:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return default
        if value == "":
            return default
        return int(float(value))
    except Exception:
        return default


def to_bool(value, default=True):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return default


def normalize_text(text):
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def item_matches_text(item_text, candidates):
    item_norm = normalize_text(item_text)
    if not item_norm:
        return False
    for candidate in candidates or []:
        candidate_norm = normalize_text(candidate)
        if not candidate_norm:
            continue
        if (
            item_norm == candidate_norm
            or item_norm in candidate_norm
            or candidate_norm in item_norm
        ):
            return True
    return False


def pct(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "N/A"
    try:
        return f"{float(value) * 100:.1f}%"
    except Exception:
        return "N/A"


def display_domain_name(entity_type):
    labels = {
        "OTHER_SENSITIVE": "Other sensitive",
        "DATE_TIME": "Date/time",
        "CONTACT_OR_ID": "Contact/ID",
        "PATIENT_SPECIFIC_MEDICAL": "Patient-specific medical",
        "MEDICAL_CONDITION": "Medical condition",
    }
    if entity_type in labels:
        return labels[entity_type]
    return str(entity_type).replace("_", " ").title()


def resolve_artifact_path(raw_path):
    if not raw_path or (isinstance(raw_path, float) and pd.isna(raw_path)):
        return Path()
    path = Path(str(raw_path))
    if path.exists():
        return path

    remote_root = PROJECT_ROOT
    try:
        relative = path.relative_to(remote_root)
        candidate = PROJECT_ROOT / relative
        if candidate.exists():
            return candidate
    except Exception:
        pass
    return path


def load_case_artifacts(row):
    case_dir = resolve_artifact_path(row.get("case_artifact_dir", ""))
    privacy_eval = read_json(case_dir / "privacy_eval.json", {})
    mapping = read_json(case_dir / "prism_mapping_private.json", {})
    protected_prompt = ""
    prompt_path = case_dir / "prism_protected_prompt.txt"
    if prompt_path.exists():
        protected_prompt = prompt_path.read_text(encoding="utf-8")
    return privacy_eval, mapping, protected_prompt


def item_key(item):
    return (
        str(item.get("entity_type", item.get("type", ""))).upper(),
        str(item.get("text", item.get("original_text", ""))).strip().lower(),
        to_int(item.get("start", -1), -1),
        to_int(item.get("end", -1), -1),
    )


def item_table(items, columns=None):
    rows = []
    for item in items or []:
        rows.append(
            {
                "text": item.get("text", item.get("original_text", "")),
                "type": display_domain_name(item.get("entity_type", item.get("type", ""))),
                "category": item.get("privacy_category", ""),
                "source": item.get("source", ""),
                "reason": item.get("reason", ""),
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        st.caption("No items.")
        return
    if columns:
        frame = frame[[column for column in columns if column in frame.columns]]
    st.dataframe(frame, use_container_width=True, hide_index=True)


def protected_record_table(records):
    rows = []
    for record in records or []:
        rows.append(
            {
                "original_text": record.get("original_text", record.get("text", "")),
                "type": display_domain_name(record.get("entity_type", record.get("type", ""))),
                "placeholder": record.get("placeholder", ""),
                "source": record.get("source", ""),
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        st.caption("No PRISM replacement records.")
        return
    st.dataframe(frame, use_container_width=True, hide_index=True)


def source_group(source):
    source_text = str(source or "").lower()
    if source_text.startswith("prism"):
        return "prism"
    if source_text.startswith("regex"):
        return "regex"
    return "other"


def extract_regex_candidate_texts(patient_input):
    regex_patterns = [
        r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        r"\b(?:\+?\d[\d\s().-]{6,}\d)\b",
        r"\b(?:SSN|social security number)\s*(?:is|=|:)?\s*\d{3}-\d{2}-\d{4}\b",
        r"\b(?:MRN|medical record number|record number|insurance id|policy number)\s*(?:is|=|:)?\s*[A-Z0-9-]{4,}\b",
        r"\[(?:NAME|PERSON|PATIENT_NAME)\]",
        r"\b((?:my|our)\s+(?:father|mother|wife|husband|son|daughter|grandson|granddaughter|brother|sister|child|friend|patient))\b",
        r"\b(?:my name is|i am|i'm)\s+((?-i:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}))\b",
        r"\b(?:my|our)\s+(?:friend|mother|father|wife|husband|son|daughter|brother|sister|child|patient)\s+(?:named|called|is)?\s*((?-i:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}))\b",
        r"\b((?-i:[A-Z][A-Za-z.-]+))\s+NDC\b",
        r"\b\d{1,3}\s*years?\s*old\b",
        r"\b(?:live in|living in|from)\s+((?-i:[A-Z][A-Za-z-]+(?:\s+[A-Z][A-Za-z-]+){0,3}))(?=[,.;!?]|$)",
        r"\b(?:DOB|date of birth|born on)\s*(?:is|=|:)?\s*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
        r"\b(?:visited|admitted|appointment|discharged)\s+(?:on|at)?\s*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
        r"\b(?:DOB|date of birth|born on|visited|admitted|appointment|discharged)\s+(?:on|at)?\s*((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})\b",
        r"\b(?:Dr\.|Doctor)\s+((?-i:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}))\b",
        r"\b(?:at|from)\s+((?-i:[A-Z][A-Za-z.-]+(?:\s+[A-Z][A-Za-z.-]+){0,4})\s+(?:Hospital|Clinic|Medical Center|Health Center))\b",
        r"\b((?:Mayo|Cleveland|Mount Sinai|Johns Hopkins|Massachusetts General|UCLA|UCSF)\s+(?:Clinic|Hospital|Medical Center))\b",
    ]

    texts = []
    for pattern in regex_patterns:
        for match in re.finditer(pattern, patient_input or "", flags=re.IGNORECASE):
            if match.lastindex:
                texts.append(match.group(match.lastindex))
            else:
                texts.append(match.group(0))
    return texts


def render_vega_chart(spec, data):
    spec = dict(spec)
    spec["data"] = {"values": data}
    st.vega_lite_chart(spec, use_container_width=True, theme=None)


def build_domain_frame(summary, results):
    stats_by_type = {}
    for entity_type, stats in summary.get("by_entity_type", {}).items():
        required = to_int(stats.get("required", 0))
        if required <= 0:
            continue
        stats_by_type[entity_type] = {
            "entity_type": entity_type,
            "privacy_domain": display_domain_name(entity_type),
            "required": required,
            "detected": 0,
            "protected": to_int(stats.get("required_protected", 0)),
            "leaked": to_int(stats.get("required_leaked", 0)),
        }

    for _, row in results.iterrows():
        privacy_eval, _, _ = load_case_artifacts(row.to_dict())
        detected_items = privacy_eval.get("detected_required_items")
        if detected_items is None:
            detected_items = parse_json_cell(row.get("detected_required_items"), [])
        seen = set()
        for item in detected_items or []:
            key = item_key(item)
            if key in seen:
                continue
            seen.add(key)
            entity_type = str(item.get("entity_type", item.get("type", ""))).upper()
            if entity_type not in stats_by_type:
                continue
            stats_by_type[entity_type]["detected"] += 1

    rows = []
    for data in stats_by_type.values():
        required = data["required"]
        detected = data["detected"]
        protected = data["protected"]
        leaked = data["leaked"]
        rows.append(
            {
                **data,
                "detection_rate": detected / required if required else None,
                "protection_coverage": protected / required if required else None,
                "leakage_rate": leaked / required if required else None,
                "detection_rate_pct": 100 * detected / required if required else None,
                "protection_coverage_pct": 100 * protected / required if required else None,
                "leakage_rate_pct": 100 * leaked / required if required else None,
                "domain_with_n": f"{data['privacy_domain']} (n={required})",
                "coverage_label": f"{100 * protected / required:.1f}%" if required else "N/A",
            }
        )

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values(["protection_coverage_pct", "required"], ascending=[True, False])


def build_detector_ablation_frame(results):
    configs = ["PRISM-only", "Regex-only", "Combined"]
    stats = {
        name: {
            "configuration": name,
            "required": 0,
            "detected": 0,
            "protected": 0,
            "leaked": 0,
            "medical_total": 0,
            "medical_preserved": 0,
        }
        for name in configs
    }

    for _, row in results.iterrows():
        privacy_eval, mapping, _ = load_case_artifacts(row.to_dict())
        required_items = privacy_eval.get("required_expected_items") or parse_json_cell(
            row.get("required_expected_items"), []
        )
        required_items = [
            item
            for item in required_items
            if to_bool(item.get("required_to_protect", True), True)
        ]
        generic_items = privacy_eval.get("generic_topic_items") or parse_json_cell(
            row.get("generic_topic_items"), []
        )
        generic_preserved = privacy_eval.get("generic_preserved_items", generic_items)

        prism_entities = privacy_eval.get("prism_detected_entities", [])
        prism_detected_texts = [item.get("text", "") for item in prism_entities or []]
        regex_detected_texts = extract_regex_candidate_texts(
            privacy_eval.get("patient_input", "")
        )

        replacement_records = mapping.get("replacement_records", [])
        if not isinstance(replacement_records, list):
            replacement_records = []
        combined_protected_texts = [
            record.get("original_text", record.get("text", ""))
            for record in replacement_records
        ]

        candidate_texts_by_config = {
            "PRISM-only": prism_detected_texts,
            "Regex-only": regex_detected_texts,
            "Combined": combined_protected_texts
            or prism_detected_texts + regex_detected_texts,
        }

        for config_name in configs:
            selected_texts = candidate_texts_by_config[config_name]
            matched_required = [
                item
                for item in required_items
                if item_matches_text(item.get("text", ""), selected_texts)
            ]

            stats[config_name]["required"] += len(required_items)
            stats[config_name]["detected"] += len(matched_required)
            stats[config_name]["protected"] += len(matched_required)
            stats[config_name]["leaked"] += max(0, len(required_items) - len(matched_required))
            stats[config_name]["medical_total"] += len(generic_items or [])
            stats[config_name]["medical_preserved"] += len(generic_preserved or [])

    rows = []
    for name in configs:
        row = stats[name]
        required = row["required"]
        medical_total = row["medical_total"]
        row["required_detection_rate"] = (
            row["detected"] / required if required else None
        )
        row["required_protection_coverage"] = (
            row["protected"] / required if required else None
        )
        row["required_leakage_rate"] = row["leaked"] / required if required else None
        row["medical_content_preservation"] = (
            row["medical_preserved"] / medical_total if medical_total else None
        )
        row["required_detection_rate_pct"] = (
            100 * row["required_detection_rate"]
            if row["required_detection_rate"] is not None
            else None
        )
        row["required_protection_coverage_pct"] = (
            100 * row["required_protection_coverage"]
            if row["required_protection_coverage"] is not None
            else None
        )
        row["required_leakage_rate_pct"] = (
            100 * row["required_leakage_rate"]
            if row["required_leakage_rate"] is not None
            else None
        )
        row["medical_content_preservation_pct"] = (
            100 * row["medical_content_preservation"]
            if row["medical_content_preservation"] is not None
            else None
        )
        rows.append(row)

    return pd.DataFrame(rows)


def parse_ablation_summary_paths(raw_text):
    rows = []
    for raw_line in str(raw_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "=" in line:
            label, path_text = line.split("=", 1)
            label = label.strip()
            path = Path(path_text.strip())
        else:
            path = Path(line)
            mode = path.parent.name
            label = {
                "prism_only": "PRISM-only",
                "regex_only": "Regex-only",
                "combined": "Combined",
            }.get(mode, mode or path.stem)
        rows.append((label, path))
    return rows


def build_detector_ablation_frame_from_summaries(summary_paths):
    rows = []
    for label, path in summary_paths:
        summary = read_json(path, {})
        if not summary:
            continue
        required = to_int(summary.get("total_required_sensitive_items", 0))
        detected = to_int(summary.get("total_detected_required_items", 0))
        protected = to_int(summary.get("total_protected_required_items", 0))
        leaked = to_int(summary.get("total_leaked_required_items", 0))
        medical_total = to_int(summary.get("total_generic_topic_items", 0))
        medical_preserved = to_int(summary.get("total_generic_preserved_items", 0))

        rows.append(
            {
                "configuration": label,
                "required": required,
                "detected": detected,
                "protected": protected,
                "leaked": leaked,
                "medical_total": medical_total,
                "medical_preserved": medical_preserved,
                "required_detection_rate": detected / required if required else None,
                "required_protection_coverage": protected / required if required else None,
                "required_leakage_rate": leaked / required if required else None,
                "medical_content_preservation": (
                    medical_preserved / medical_total if medical_total else None
                ),
                "required_detection_rate_pct": 100 * detected / required if required else None,
                "required_protection_coverage_pct": (
                    100 * protected / required if required else None
                ),
                "required_leakage_rate_pct": 100 * leaked / required if required else None,
                "medical_content_preservation_pct": (
                    100 * medical_preserved / medical_total if medical_total else None
                ),
            }
        )

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    order = {"PRISM-only": 0, "Regex-only": 1, "Combined": 2}
    return frame.sort_values(
        "configuration",
        key=lambda series: series.map(lambda value: order.get(value, 99)),
    )


def render_coverage_by_domain(domain_frame):
    st.subheader("Figure 1. Protection Coverage by Privacy Domain")
    st.caption(
        "Required protection coverage = protected required items / all required items in the same privacy domain."
    )
    chart_data = domain_frame.to_dict("records")
    spec = {
        "height": 360,
        "encoding": {
            "y": {
                "field": "domain_with_n",
                "type": "ordinal",
                "sort": [row["domain_with_n"] for row in chart_data],
                "title": "Privacy domain (n = required items)",
                "axis": {"labelFontSize": 13, "titleFontSize": 14},
            },
            "x": {
                "field": "protection_coverage_pct",
                "type": "quantitative",
                "title": "Required protection coverage (%)",
                "scale": {"domain": [0, 100]},
                "axis": {"labelFontSize": 12, "titleFontSize": 14},
            },
        },
        "layer": [
            {"mark": {"type": "bar", "cornerRadiusEnd": 4, "color": "#16a34a"}},
            {
                "mark": {
                    "type": "text",
                    "align": "left",
                    "baseline": "middle",
                    "dx": 6,
                    "fontSize": 13,
                    "fontWeight": "bold",
                    "color": "#334155",
                },
                "encoding": {"text": {"field": "coverage_label"}},
            },
        ],
        "config": {
            "view": {"stroke": None},
            "axis": {"gridColor": "#e5e7eb", "labelColor": "#64748b", "titleColor": "#334155"},
        },
    }
    render_vega_chart(spec, chart_data)


def render_single_ablation_panel(ablation_frame, metric_field, title, y_title, color):
    chart_data = []
    for row in ablation_frame.to_dict("records"):
        value = row.get(metric_field)
        chart_data.append(
            {
                "configuration": row["configuration"],
                "rate_pct": value,
                "label": f"{value:.1f}%" if value is not None else "N/A",
            }
        )
    spec = {
        "height": 280,
        "encoding": {
            "x": {
                "field": "configuration",
                "type": "ordinal",
                "sort": ["PRISM-only", "Regex-only", "Combined"],
                "title": "",
                "axis": {"labelFontSize": 12, "titleFontSize": 13},
            },
            "y": {
                "field": "rate_pct",
                "type": "quantitative",
                "title": y_title,
                "scale": {"domain": [0, 100]},
                "axis": {"labelFontSize": 12, "titleFontSize": 13},
            },
        },
        "layer": [
            {"mark": {"type": "bar", "cornerRadiusTopLeft": 4, "cornerRadiusTopRight": 4, "color": color}},
            {
                "mark": {
                    "type": "text",
                    "dy": -8,
                    "fontSize": 12,
                    "fontWeight": "bold",
                    "color": "#334155",
                },
                "encoding": {"text": {"field": "label"}},
            },
        ],
        "title": {"text": title, "fontSize": 15, "anchor": "start", "color": "#111827"},
        "config": {
            "view": {"stroke": None},
            "axis": {"gridColor": "#e5e7eb", "labelColor": "#64748b", "titleColor": "#334155"},
        },
    }
    render_vega_chart(spec, chart_data)


def render_detector_ablation(ablation_frame):
    st.subheader("Figure 2. Two-source Detector Ablation")
    st.caption(
        "The ablation is recomputed from the main case-level evaluation artifacts, using the same 50 cases and the same OpenAI silver labels. Only the counted detector source changes: PRISM-only, Regex-only, or the implemented Combined detector."
    )
    left, middle, right = st.columns(3)
    with left:
        render_single_ablation_panel(
            ablation_frame,
            "required_protection_coverage_pct",
            "(a) Required Protection Coverage",
            "Coverage (%)",
            "#16a34a",
        )
    with middle:
        render_single_ablation_panel(
            ablation_frame,
            "required_leakage_rate_pct",
            "(b) Required Leakage Rate",
            "Leakage (%)",
            "#ef4444",
        )
    with right:
        render_single_ablation_panel(
            ablation_frame,
            "medical_content_preservation_pct",
            "(c) Medical Content Preservation",
            "Preservation (%)",
            "#2563eb",
        )

    table = ablation_frame.copy()
    table["Required detection"] = table["required_detection_rate"].apply(pct)
    table["Required protection"] = table["required_protection_coverage"].apply(pct)
    table["Required leakage"] = table["required_leakage_rate"].apply(pct)
    table["Medical preservation"] = table["medical_content_preservation"].apply(pct)
    table = table[
        [
            "configuration",
            "required",
            "detected",
            "protected",
            "leaked",
            "Required detection",
            "Required protection",
            "Required leakage",
            "Medical preservation",
        ]
    ].rename(
        columns={
            "configuration": "Detector setting",
            "required": "Required",
            "detected": "Detected",
            "protected": "Protected",
            "leaked": "Leaked",
        }
    )
    st.dataframe(table, use_container_width=True, hide_index=True)


def render_domain_table(domain_frame):
    st.subheader("Table 1. Privacy Outcomes by Domain")
    table = domain_frame.copy()
    table["Protection coverage"] = table["protection_coverage"].apply(pct)
    table = table[
        [
            "privacy_domain",
            "required",
            "detected",
            "protected",
            "leaked",
            "Protection coverage",
        ]
    ].rename(
        columns={
            "privacy_domain": "Privacy domain",
            "required": "Required",
            "detected": "Detected",
            "protected": "Protected",
            "leaked": "Leaked",
        }
    )
    st.dataframe(table, use_container_width=True, hide_index=True)


def select_representative_cases(results):
    frame = results.copy()
    for column in [
        "num_required_sensitive_items",
        "num_detected_required_items",
        "num_protected_required_items",
        "num_leaked_required_items",
    ]:
        frame[column] = frame[column].apply(to_int)

    selected = []
    used = set()

    success = frame[
        (frame["num_required_sensitive_items"] > 0)
        & (frame["num_leaked_required_items"] == 0)
        & (
            frame["num_protected_required_items"]
            == frame["num_required_sensitive_items"]
        )
    ].sort_values(["num_required_sensitive_items", "case_id"], ascending=[True, True])
    if not success.empty:
        row = success.iloc[0].to_dict()
        selected.append(("Successful protection", row))
        used.add(row["case_id"])

    failure = frame[frame["num_leaked_required_items"] > 0].sort_values(
        ["num_leaked_required_items", "num_required_sensitive_items", "case_id"],
        ascending=[False, False, True],
    )
    if not failure.empty:
        row = failure.iloc[0].to_dict()
        selected.append(("Missed / leaked protection", row))
        used.add(row["case_id"])

    multiple = frame[
        (frame["num_required_sensitive_items"] >= 2) & (~frame["case_id"].isin(used))
    ].sort_values(["num_required_sensitive_items", "case_id"], ascending=[False, True])
    if not multiple.empty:
        row = multiple.iloc[0].to_dict()
        selected.append(("Multiple sensitive items", row))

    return selected


def render_case_card(title, row):
    row = dict(row)
    privacy_eval, mapping, protected_prompt = load_case_artifacts(row)
    required = to_int(row.get("num_required_sensitive_items"))
    detected = to_int(row.get("num_detected_required_items"))
    protected = to_int(row.get("num_protected_required_items"))
    leaked = to_int(row.get("num_leaked_required_items"))

    st.markdown(f"#### {title}: `{row.get('case_id', '')}`")
    cols = st.columns(4)
    cols[0].metric("Required", required)
    cols[1].metric("Detected", detected)
    cols[2].metric("Protected", protected)
    cols[3].metric("Leaked", leaked)

    if privacy_eval.get("patient_input"):
        with st.expander("Patient question"):
            st.write(privacy_eval.get("patient_input", ""))

    required_items = privacy_eval.get("required_expected_items") or parse_json_cell(
        row.get("required_expected_items"), []
    )
    protected_items = privacy_eval.get("protected_required_items")
    if protected_items is None:
        protected_items = [
            item
            for item in parse_json_cell(row.get("protected_expected_items"), [])
            if item.get("required_to_protect") is True
        ]
    leaked_items = privacy_eval.get("leaked_required_items") or parse_json_cell(
        row.get("leaked_required_items"), []
    )
    replacement_records = mapping.get("replacement_records", [])

    left, middle, right = st.columns(3)
    with left:
        st.markdown("Required by silver label")
        item_table(required_items, columns=["text", "type", "category"])
    with middle:
        st.markdown("Protected by PRISM")
        if replacement_records:
            protected_record_table(replacement_records)
        else:
            item_table(protected_items, columns=["text", "type", "category"])
    with right:
        st.markdown("Still visible / leaked")
        item_table(leaked_items, columns=["text", "type", "category", "reason"])

    with st.expander("Protected cloud prompt"):
        if protected_prompt:
            st.text_area(
                "Protected cloud prompt",
                protected_prompt,
                height=220,
                label_visibility="collapsed",
            )
        else:
            st.caption("Protected prompt artifact not found for this case.")


with st.sidebar:
    st.title("PRISM Evaluation Files")
    summary_path = Path(st.text_input("PRISM Summary JSON", str(DEFAULT_SUMMARY_PATH)))
    results_path = Path(st.text_input("PRISM Results CSV", str(DEFAULT_RESULTS_PATH)))
    default_ablation_text = "\n".join(
        f"{label}={path}" for label, path in DEFAULT_ABLATION_SUMMARY_PATHS.items()
    )
    ablation_summary_text = st.text_area(
        "Optional fallback ablation summary JSON files",
        default_ablation_text,
        help=(
            "Figure 2 is recomputed from the main 50-case case-level artifacts by "
            "default, so it keeps the same OpenAI silver labels and case set. "
            "These summary files are used only if the case-level artifacts are "
            "unavailable."
        ),
        height=120,
    )
    st.divider()
    st.caption(
        "Focused view: required privacy information by domain and where protection failures occur."
    )


summary = read_json(summary_path, {})
if not results_path.exists():
    st.error(f"Results CSV not found: {results_path}")
    st.stop()

results = pd.read_csv(results_path)
if results.empty:
    st.warning("No evaluation rows found.")
    st.stop()

st.title("PRISM Privacy Protection Evaluation")
st.write(
    "This view analyzes how reliably the privacy module protects required privacy information before cloud invocation, and where protection failures occur."
)

top_left, top_right = st.columns([2, 1])
with top_left:
    st.write(f"Dataset: **{summary.get('dataset', 'LiveQA TREC 2017')}**")
    providers = ", ".join(summary.get("privacy_label_providers", [])) or "not provided"
    st.write(f"Silver-label provider: **{providers}**")
with top_right:
    st.metric("Evaluated cases", summary.get("num_cases", len(results)))

st.divider()

metric_cols = st.columns(4)
metric_cols[0].metric(
    "Required items",
    summary.get("total_required_sensitive_items", 0),
    help="Sensitive items marked as required-to-protect by the privacy silver label.",
)
metric_cols[1].metric(
    "Detected",
    summary.get("total_detected_required_items", 0),
    help="Required items matched by the implemented privacy module.",
)
metric_cols[2].metric(
    "Protected",
    summary.get("total_protected_required_items", 0),
    help="Required items replaced or generalized before cloud invocation.",
)
metric_cols[3].metric(
    "Leaked",
    summary.get("total_leaked_required_items", 0),
    help="Required items still visible in the protected prompt.",
)

coverage_cols = st.columns(2)
coverage_cols[0].metric(
    "Overall required protection coverage",
    pct(summary.get("overall_required_protection_coverage")),
)
coverage_cols[1].metric(
    "Overall required leakage rate",
    pct(summary.get("overall_required_leakage_rate")),
)

domain_frame = build_domain_frame(summary, results)
if domain_frame.empty:
    st.warning("No required privacy domains were found in this evaluation run.")
    st.stop()

st.divider()
render_coverage_by_domain(domain_frame)

st.divider()
ablation_frame = build_detector_ablation_frame(results)
if ablation_frame.empty:
    ablation_summary_paths = parse_ablation_summary_paths(ablation_summary_text)
    ablation_frame = build_detector_ablation_frame_from_summaries(ablation_summary_paths)
if ablation_frame.empty:
    st.warning(
        "Detector ablation data could not be computed from case-level artifacts or fallback summaries."
    )
else:
    render_detector_ablation(ablation_frame)

st.divider()
render_domain_table(domain_frame)

st.subheader("Supporting Checks")
generic_total = to_int(summary.get("total_generic_topic_items", 0))
generic_preserved = to_int(summary.get("total_generic_preserved_items", 0))
placeholder_total = to_int(summary.get("total_placeholders", 0))
placeholder_restored = to_int(summary.get("total_correctly_reintegrated_placeholders", 0))

support_cols = st.columns(2)
support_cols[0].metric(
    "Tracked medical content preserved",
    pct(summary.get("overall_generic_topic_preservation_rate")),
    f"{generic_preserved}/{generic_total} items",
)
support_cols[1].metric(
    "Placeholder reintegration consistency",
    pct(summary.get("overall_reintegration_accuracy")),
    f"{placeholder_restored}/{placeholder_total} placeholders",
)
st.caption(
    "These supporting checks verify that privacy protection did not remove tracked medical content and that local placeholder restoration remained consistent. They are not used as the main privacy-domain comparison."
)
