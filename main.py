

def render_cloud_diagnostics() -> None:
    with st.expander("Cloud Storage & Local Backup Diagnostics", expanded=True):
        events, images = pending_cloud_counts()
        with CLOUD_STATUS_LOCK:
            status = dict(CLOUD_STATUS)
        gcs, _ = get_cloud_runtime_clients()

        c1, c2 = st.columns(2)
        c1.metric("GCS Client", "Connected" if gcs else "Unavailable")
        c2.metric("Pending Queue", f"{events} events / {images} imgs")

        st.caption(
            f"Local SQLite DB: `{os.path.abspath(CONFIG['DB_FILE'])}` | "
            f"Local Image Archive: `{os.path.abspath(CONFIG['LOCAL_ARCHIVE_DIR'])}`"
        )

        err = status.get("storage_error") or status.get("last_error")
        if err:
            st.error(f"Cloud Sync Error: {str(err)[:600]}")
        if status.get("storage_success") or status.get("last_success"):
            st.success(f"Last Cloud Sync: {status.get('storage_success') or status.get('last_success')}")

        b1, b2 = st.columns(2)
        with b1:
            if st.button("Test Cloud Storage Connection", key="test_cloud_write_btn", use_container_width=True):
                with st.spinner("Testing Google Cloud Storage write access..."):
                    st.session_state["cloud_probe_result"] = cloud_write_self_test()
        with b2:
            if st.button("Sync Pending Queue Now", key="force_sync_now_btn", use_container_width=True):
                with st.spinner("Uploading pending events and images to GCS..."):
                    configure_cloud_from_secrets()
                    get_gcp_clients()
                    sync_cloud_once()
                st.rerun()

        for service, result in st.session_state.get("cloud_probe_result", {}).items():
            if "succeeded" in result:
                st.success(f"{service}: {result}")
            else:
                st.error(f"{service}: {result}")


# =============================================================================
# DATA LOGS (includes Export Reports & Local Backup Package)
# =============================================================================
def _build_forensic_display_df() -> Optional[pd.DataFrame]:
    if not st.session_state.alert_history:
        return None

    df = pd.DataFrame(list(st.session_state.alert_history))

    display_cols = [
        "timestamp",
        "severity",
        "matched_source",
        "matched_keyword",
        "yara_severity",
        "visual_severity",
        "confidence",
        "latency",
        "fire_ratio",
        "smoke_ratio",
        "success",
        "description",
        "yolo_detected",
        "yolo_classes",
        "yolo_confidence",
    ]

    display_df = df[display_cols].copy()
    display_df["latency_ms"] = (display_df["latency"] * 1000).round(1)
    display_df["confidence"] = (display_df["confidence"] * 100).round(1).astype(str) + "%"
    display_df = display_df.drop(columns=["latency"])
    return display_df


def _build_local_backup_zip() -> Optional[bytes]:
    buf = io.BytesIO()
    has_files = False
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        if os.path.isfile(CONFIG["DB_FILE"]):
            zf.write(CONFIG["DB_FILE"], arcname="cybervision_buffer.db")
            has_files = True
        archive_dir = CONFIG["LOCAL_ARCHIVE_DIR"]
        if os.path.isdir(archive_dir):
            for fname in sorted(os.listdir(archive_dir)):
                fpath = os.path.join(archive_dir, fname)
                if os.path.isfile(fpath):
                    zf.write(fpath, arcname=os.path.join("local_hazard_backups", fname))
                    has_files = True
    return buf.getvalue() if has_files else None


def render_data_logs_page() -> None:
    display_df = _build_forensic_display_df()

    header_col, export_col, reset_col = st.columns([4, 1.6, 1.2])
    with header_col:
        st.markdown("### Data Logs")
        st.markdown(
            "<p class='muted'>Full forensic event history, local SQLite backup, and Google Cloud Storage sync.</p>",
            unsafe_allow_html=True,
        )

    with export_col:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        if display_df is None:
            st.button(
                "Export report",
                icon=":material/download:",
                use_container_width=True,
                disabled=True,
                key="export_csv_disabled_btn",
                help="No events logged yet — nothing to export.",
            )
        else:
            st.download_button(
                "Export report",
                icon=":material/download:",
                data=display_df.to_csv(index=False).encode("utf-8"),
                file_name=f"cybervision_forensic_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True,
                key="download_csv_btn",
                help=f"Download {len(display_df)} logged events as CSV.",
            )

    with reset_col:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        if st.button(
            "Reset logs",
            icon=":material/restart_alt:",
            use_container_width=True,
            key="reset_logs_btn",
            help="Clears in-memory session logs only; SQLite history and pending uploads are preserved",
        ):
            st.session_state.alert_history.clear()
            st.session_state.latency_history.clear()
            st.session_state.latest_detection = None
            st.session_state.yolo_severity = "NORMAL"
            st.toast("Session logs reset; saved SQLite hazard records were preserved.")
            st.rerun()

    render_cloud_diagnostics()

    st.markdown("#### Saved Local Backup (SQLite & Captured Evidence)")
    try:
        saved_df = read_local_hazard_history()
        if not saved_df.empty:
            st.dataframe(saved_df, use_container_width=True, hide_index=True)
        else:
            st.info("No hazard events saved in local SQLite yet. You can still download the local database/archive if present.")

        zip_bytes = _build_local_backup_zip()
        if zip_bytes:
            st.download_button(
                "Download Local Backup Package (.zip — SQLite DB + Captured Evidence)",
                icon=":material/folder_zip:",
                data=zip_bytes,
                file_name=f"cybervision_local_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
                mime="application/zip",
                key="download_local_zip_btn",
            )
        else:
            st.caption("No local database or captured evidence files are available to package yet.")
    except Exception as exc:
        st.error(f"Could not read local hazard history: {type(exc).__name__}: {exc}")

    st.markdown("#### Current Session Stream Log")
    if display_df is None:
        st.info("No events logged in current session yet.")
        return

    st.caption(f"{len(display_df)} events ready to export.")
    st.dataframe(display_df.iloc[::-1], use_container_width=True, hide_index=True)


def render_charts() -> None:
    c1, c2 = st.columns(2)
    metrics_df = pd.DataFrame(list(st.session_state.metrics_history))

    if not metrics_df.empty:
        metrics_df = metrics_df.set_index("time")
        with c1:
            st.markdown("#### CPU/RAM Usage")
            st.line_chart(metrics_df[["cpu", "ram"]])
    else:
        c1.info("No resource metrics yet.")

    if st.session_state.alert_history: