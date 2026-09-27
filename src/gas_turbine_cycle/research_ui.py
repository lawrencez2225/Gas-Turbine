"""Small Streamlit panels for reproducibility and independent verification."""

import pandas as pd
import streamlit as st

from .cases import (
    ResearchCase,
    StudySettings,
    bundle_bytes,
    case_bytes,
    mechanism_fingerprint,
    parse_case,
)
from .exports import csv_bytes
from .i18n import get_language, tr
from .verification import SOURCES, run_benchmarks

MECHANISM_LABELS = {
    "hychem-a2-nox": "HyChem A2NOx（含 NOx）",
    "ndodecane-reitz": "nDodecane-Reitz（不含 NOx 化学）",
}
MAP_LABELS = {
    "bpr_fpr": "BPR / FPR",
    "opr_tit": "OPR / TIT",
    "altitude_mach": "高度 / Mach",
}
WIDGETS = {
    "altitude_m": "tf_altitude_m",
    "flight_mach": "tf_flight_mach",
    "manual_ambient_temperature_k": "tf_manual_temperature_k",
    "core_air_mass_flow_kg_s": "tf_core_flow",
    "bypass_ratio": "tf_bypass_ratio",
    "fan_pressure_ratio": "tf_fpr",
    "overall_pressure_ratio": "tf_opr",
    "turbine_inlet_temperature_k": "tf_tit",
    "inlet_pressure_recovery": "tf_inlet_recovery",
    "high_spool_mechanical_efficiency": "tf_high_mechanical",
    "low_spool_mechanical_efficiency": "tf_low_mechanical",
    "combustor_pressure_recovery": "tf_combustor_recovery",
    "core_duct_pressure_recovery": "tf_core_duct_recovery",
    "bypass_duct_pressure_recovery": "tf_bypass_duct_recovery",
    **{
        name: "tf_" + name
        for name in (
            "fan_efficiency",
            "hpc_efficiency",
            "hpt_efficiency",
            "lpt_efficiency",
            "combustion_efficiency",
            "core_nozzle_efficiency",
            "bypass_nozzle_efficiency",
        )
    },
}


def apply_case_to_state(case, state):
    # Called before input widgets exist in the new rerun.
    for name, key in WIDGETS.items():
        value = getattr(case.inputs, name)
        state[key] = (
            int(value)
            if name == "turbine_inlet_temperature_k"
            else float(value)
        )
    state.update(
        {
            "tf_preset": "自定义",
            "tf_ambient_mode": (
                "ISA" if case.inputs.ambient_mode == "isa" else "手动"
            ),
            "tf_manual_pressure_kpa": (
                case.inputs.manual_ambient_pressure_pa / 1000
            ),
            "tf_mechanism": MECHANISM_LABELS[case.mechanism],
            "tf_case_label": case.label,
            "tf_map_kind": MAP_LABELS[case.study.map_kind],
            "tf_map_resolution": case.study.resolution,
            "tf_primary_phi": case.study.primary_phi,
            "tf_residence_ms": case.study.residence_time_ms,
            "tf_case_hidden_inputs": case.inputs,
        }
    )
    job = state.get("tf_scan_job")
    if job is not None:
        job.cancel()
    for key in (
        "tf_map_result",
        "tf_map_signature",
        "tf_finite_rate_result",
        "tf_finite_rate_signature",
        "tf_publication_files",
        "tf_publication_signature",
        "tf_scan_job",
        "tf_scan_signature",
    ):
        state.pop(key, None)


def case_import_sidebar():
    with st.sidebar.expander(tr("恢复已保存算例", "Restore saved case")):
        upload = st.file_uploader(
            tr("选择算例 JSON", "Select case JSON"),
            type=["json"],
            key="tf_case_upload",
        )
        if st.button(
            tr("应用算例参数", "Apply case parameters"),
            disabled=upload is None,
            key="tf_apply_case",
        ):
            try:
                case, record = parse_case(upload.getvalue())
                current = mechanism_fingerprint(case.mechanism)
                old_mechanism = record.get("mechanism", {})
                previous = (
                    old_mechanism.get("sha256")
                    if isinstance(old_mechanism, dict)
                    else None
                )
                apply_case_to_state(case, st.session_state)
                st.session_state["tf_case_import_notice"] = bool(
                    previous and previous != current["sha256"]
                )
            except (ValueError, OSError) as error:
                st.error(
                    tr("算例未加载：", "Case was not loaded: ") + str(error)
                )
        if "tf_case_import_notice" in st.session_state:
            st.caption(
                tr(
                    "参数已恢复，将使用当前代码重新计算；历史版本信息仅作追溯。",
                    "Parameters restored and recalculated with current code; "
                    "historical version details are retained for "
                    "traceability only.",
                )
            )
            if st.session_state["tf_case_import_notice"]:
                st.caption(
                    tr(
                        "注意：本地机理与保存时不同。",
                        "Note: the local mechanism differs from the "
                        "saved version.",
                    )
                )


def current_case(inputs, mechanism):
    state = st.session_state
    kind = next(
        (k for k, v in MAP_LABELS.items() if v == state.get("tf_map_kind")),
        "bpr_fpr",
    )
    return ResearchCase(
        state.get("tf_case_label", "未命名算例").strip() or "未命名算例",
        inputs,
        mechanism,
        StudySettings(
            kind,
            int(state.get("tf_map_resolution", 31)),
            float(state.get("tf_primary_phi", 0.8)),
            float(state.get("tf_residence_ms", 2.0)),
        ),
    )


def case_export_panel(inputs, mechanism, tables, prepared=None):
    st.subheader(tr("可复现算例", "Reproducible case"))
    if "tf_case_label" not in st.session_state:
        st.session_state["tf_case_label"] = tr("未命名算例", "Untitled case")
    st.text_input(
        tr("算例名称", "Case name"), max_chars=100, key="tf_case_label"
    )
    case = current_case(inputs, mechanism)
    raw = case_bytes(case)
    st.caption(
        tr(
            "JSON 恢复全部输入与研究设置；ZIP 同时保存结果表、版本和机理指纹。"
            "导入后重新计算，不信任历史结果。",
            "JSON restores all inputs and study settings. The ZIP bundle also "
            "includes result tables, software versions and the mechanism "
            "fingerprint. Imported cases are recalculated, "
            "not loaded as trusted results.",
        )
    )
    st.download_button(
        tr("保存算例 JSON", "Save case JSON"),
        raw,
        "turbofan_case.json",
        "application/json",
        key="tf_save_case",
    )
    figures = (
        {}
        if not prepared
        else {
            f"{prepared['stem']}.{ext}": prepared[ext]
            for ext in ("png", "svg", "pdf")
        }
    )
    archive = bundle_bytes(
        raw,
        {name: csv_bytes(frame) for name, frame in tables.items()},
        figures,
    )
    st.download_button(
        tr("保存研究资料包 ZIP", "Save research bundle ZIP"),
        archive,
        "turbofan_research.zip",
        "application/zip",
        key="tf_save_bundle",
    )


def comparison_panel(solver):
    st.subheader(tr("算例对比", "Case comparison"))
    uploads = st.file_uploader(
        tr("选择 2–6 个算例 JSON", "Select 2–6 case JSON files"),
        type=["json"],
        accept_multiple_files=True,
        key="tf_compare_upload",
    )
    signature = tuple(item.getvalue() for item in uploads)
    if st.session_state.get("tf_compare_signature") != signature:
        st.session_state.pop("tf_compare_table", None)
    if st.button(
        tr("重新计算并对比", "Recalculate and compare"),
        disabled=not 2 <= len(uploads) <= 6,
        key="tf_compare_cases",
    ):
        rows = []
        with st.spinner(
            tr(
                "正在用当前版本重算各算例…",
                "Recalculating each case with the current version…",
            )
        ):
            for upload in uploads:
                try:
                    case, _ = parse_case(upload.getvalue())
                    result = solver(case.inputs, case.mechanism)
                    row = {
                        "算例": case.label,
                        "机理": case.mechanism,
                        "高度_m": case.inputs.altitude_m,
                        "Mach": case.inputs.flight_mach,
                        "OPR": case.inputs.overall_pressure_ratio,
                        "BPR": case.inputs.bypass_ratio,
                        "TIT_K": case.inputs.turbine_inlet_temperature_k,
                        "状态": (
                            "有效" if result.valid else ";".join(result.issues)
                        ),
                    }
                    if result.valid:
                        row.update(
                            {
                                "净推力_kN": result.thrust.net_thrust_n / 1000,
                                "TSFC_kg_kN_h": (
                                    result.metrics.tsfc_kg_per_kn_h
                                ),
                                "总效率": result.metrics.overall_efficiency,
                            }
                        )
                    rows.append(row)
                except (ValueError, OSError) as error:
                    rows.append({"算例": upload.name, "状态": str(error)})
        st.session_state["tf_compare_table"] = pd.DataFrame(rows)
        st.session_state["tf_compare_signature"] = signature
    if "tf_compare_table" in st.session_state:
        table = st.session_state["tf_compare_table"]
        display = table.copy()
        if get_language() == "en":
            display = display.rename(
                columns={
                    "算例": "Case",
                    "机理": "Mechanism",
                    "高度_m": "Altitude / m",
                    "TIT_K": "TET / K",
                    "状态": "Status",
                    "净推力_kN": "Net thrust / kN",
                    "总效率": "Overall efficiency",
                    "TSFC_kg_kN_h": "TSFC / (kg/(kN·h))",
                }
            )
            if "Status" in display:
                display["Status"] = display["Status"].replace(
                    {"有效": "Valid"}
                )
        st.dataframe(display, hide_index=True)
        st.download_button(
            tr("下载对比 CSV", "Download comparison CSV"),
            csv_bytes(table),
            "case_comparison.csv",
            "text/csv",
            key="tf_download_comparison",
        )


def verification_panel():
    st.subheader(tr("独立解析基准", "Independent analytical benchmarks"))
    st.info(
        tr(
            "这是数值实现验证，不是真实发动机实验验证。基准采用定比热、"
            "简化热加入和理想喷管；不验证 Cantera 机理或排放预测精度。",
            "This is numerical verification, not experimental validation "
            "against a real engine. Benchmarks use constant specific heats, "
            "simplified heat addition and ideal nozzles. They do not validate "
            "Cantera mechanisms or emissions-prediction accuracy.",
        )
    )
    st.caption(
        tr(
            "3 个工况、75 项对照；绝对容差 = 1e−8 + 1e−7 × |参考值|。"
            "参考路径不调用发动机部件求解器。",
            "Three cases, 75 comparisons; absolute tolerance = "
            "1e−8 + 1e−7 × |reference value|. The independent reference "
            "calculation does not call the engine component solvers.",
        )
    )
    if st.button(
        tr("运行标准工况验证", "Run benchmark verification"), key="tf_verify"
    ):
        st.session_state["tf_verification"] = run_benchmarks()
    if "tf_verification" in st.session_state:
        frame = st.session_state["tf_verification"]
        passed = int(frame.passed.sum())
        (st.success if passed == len(frame) else st.error)(
            tr(
                f"通过 {passed} / {len(frame)} 项",
                f"Passed {passed} / {len(frame)} checks",
            )
        )
        st.dataframe(frame, hide_index=True)
        st.download_button(
            tr("下载验证报告 CSV", "Download verification report CSV"),
            csv_bytes(frame),
            "analytic_verification.csv",
            "text/csv",
            key="tf_download_verification",
        )
    for title, url in SOURCES.items():
        st.markdown(f"[{title}]({url})")
