"""Responsive scans; incomplete grids never enter publication exports."""

import pandas as pd
import streamlit as st

from .exports import csv_bytes
from .i18n import tr
from .scans import make_spec, start_scan


@st.fragment(run_every=1.0)
def scan_progress():
    job = st.session_state.get("tf_scan_job")
    if job is None:
        return
    snap = job.snapshot()
    count, total = len(snap["rows"]), snap["total"]
    invalid = sum(not row["valid"] for row in snap["rows"])
    st.progress(
        count / total,
        text=(
            tr(
                f"已计算 {count}/{total} · 无效点 {invalid} · "
                f"未计算 {total - count}",
                f"Computed {count}/{total} · Invalid {invalid} · "
                f"Remaining {total - count}",
            )
        ),
    )
    seconds = snap["elapsed_s"]
    fresh = count - snap["resumed_points"]
    rate = fresh / seconds if seconds > 0 else 0
    st.caption(
        tr(
            f"本次 {seconds:.1f} s · 从断点恢复 {snap['resumed_points']} 点 ·"
            f" {snap['workers']} 个计算进程 · {rate:.2f} 点/s",
            f"Elapsed {seconds:.1f} s · "
            f"Resumed {snap['resumed_points']} points · "
            f"{snap['workers']} workers · {rate:.2f} points/s",
        )
    )
    if snap["status"] == "running":
        if st.button(
            tr("停止并保留进度", "Stop and save progress"),
            key="tf_cancel_scan",
        ):
            job.cancel()
            st.info(
                tr(
                    "停止请求已收到；当前小批次完成后保存，"
                    "最多等待每个进程 4 个工况。",
                    "Stop requested. Progress is saved after the current "
                    "batch, with at most four operating points per worker.",
                )
            )
    elif snap["status"] == "complete":
        st.success(
            tr(
                "扫描完成，结果已接入图表与资料包。",
                "Scan complete. Results are available in charts "
                "and the research bundle.",
            )
        )
        signature = st.session_state.get("tf_scan_signature")
        if st.session_state.get("tf_map_signature") != signature:
            st.session_state["tf_map_result"] = job.result()
            st.session_state["tf_map_signature"] = signature
            st.rerun()
    else:
        st.warning(
            tr(
                "扫描已停止；再次运行可继续。",
                "Scan stopped; run again to resume.",
            )
            if snap["status"] == "cancelled"
            else tr("扫描失败：", "Scan failed: ") + str(snap["error"])
        )
        if snap["rows"]:
            rows = []
            for point in snap["rows"]:
                r, c = divmod(point["index"], len(job.spec.x_values))
                rows.append(
                    {
                        job.spec.x_name: job.spec.x_values[c],
                        job.spec.y_name: job.spec.y_values[r],
                        **point,
                    }
                )
            st.download_button(
                tr(
                    "下载已完成点（非完整参数图）",
                    "Download completed points (incomplete map)",
                ),
                csv_bytes(pd.DataFrame(rows)),
                "partial_scan.csv",
                "text/csv",
                key="tf_partial_scan",
            )


def scan_controls(inputs, mechanism, kind, resolution, signature):
    job = st.session_state.get("tf_scan_job")
    if (
        job is not None
        and st.session_state.get("tf_scan_signature") != signature
    ):
        job.cancel()
        st.session_state.pop("tf_scan_job", None)
        st.session_state.pop("tf_scan_signature", None)
        job = None
    workers = st.selectbox(
        tr("计算进程数", "Number of workers"),
        (1, 2, 4),
        index=0,
        key="tf_scan_workers",
        help=(
            tr(
                "1 个进程内后台计算最省内存；"
                "2/4 个独立进程可加速大网格，但启动有开销。",
                "One background worker uses the least memory. Two or four "
                "separate processes can speed up large grids, "
                "with start-up overhead.",
            )
        ),
    )
    resume = st.checkbox(
        tr(
            "继续相同算例的已保存进度",
            "Resume saved progress for the same case",
        ),
        value=True,
        key="tf_scan_resume",
    )
    running = job is not None and job.status == "running"
    if st.button(
        tr("运行参数研究", "Run parametric study"),
        type="primary",
        key="tf_run_map",
        disabled=running,
    ):
        try:
            spec = make_spec(inputs, mechanism, kind, resolution)
            st.session_state["tf_scan_job"] = start_scan(
                spec, workers=workers, resume=resume
            )
            st.session_state["tf_scan_signature"] = signature
            st.session_state.pop("tf_map_signature", None)
            st.session_state.pop("tf_map_result", None)
        except (OSError, ValueError) as error:
            st.error(tr("无法开始扫描：", "Cannot start scan: ") + str(error))
    st.caption(
        tr(
            "断点保存在本项目 .local/scans。"
            "代码、物性库、燃烧机理或参数改变时，"
            "不复用旧断点。高度/Mach 图始终采用 ISA。",
            "Checkpoints are stored in this project's .local/scans directory. "
            "Changes to code, property libraries, reaction mechanisms or "
            "parameters invalidate old checkpoints. "
            "Altitude/Mach maps always use ISA.",
        )
    )
    scan_progress()
