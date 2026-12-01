


































    if not metrics_df.empty:
        metrics_df = metrics_df.set_index("time")
        with c1:
            st.markdown("#### CPU/RAM Usage")
            st.line_chart(metrics_df[["cpu", "ram"]])
    else:
        c1.info("No resource metrics yet.")

    if st.session_state.alert_history:
        alert_df = pd.DataFrame(list(st.session_state.alert_history))
        severity_counts = (
            alert_df["severity"].value_counts().reindex(["NORMAL", "MEDIUM", "HIGH", "CRITICAL"]).fillna(0)
        )
        with c2:
            st.markdown("#### Severity Distribution")
            st.bar_chart(severity_counts)
    else:
        c2.info("No alert statistics yet.")


def render_analytics_page() -> None:
    st.markdown("### Analytics")
    st.markdown(
        "<p class='muted'>Resource usage trends and hazard severity distribution.</p>",
        unsafe_allow_html=True,
    )
    render_charts()


def _render_critical_system_load_banner() -> None:
    if ResourceGovernor.level() != 2:
        return

    with RESOURCE_LOAD_LOCK:
        cpu = float(RESOURCE_LOAD["cpu"])
        ram = float(RESOURCE_LOAD["ram"])

    st.error(
        f"Critical System Load! CPU: {cpu:.2f}% | RAM: {ram:.2f}%. System throttling.",
        icon=":material/error:",
    )


def render_dashboard_page() -> None:
    st.fragment(_render_critical_system_load_banner, run_every=2.0)()
    render_dashboard_header()

    video_col, stats_col = st.columns([2.6, 1], gap="medium")

    safe_mode = str(st.query_params.get("safe", "")) == "1"

    with video_col:
        with st.container():
            if safe_mode:
                st.info("Safe mode: camera and WebRTC are disabled for diagnostics.")
            else:
                render_video_feed()
            render_video_status_bar()

    with stats_col:
        render_live_stats_panel()
        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
        render_dashboard_settings_panel()

    st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)
    st.markdown("#### Live Trends")
    render_resource_trend_preview()


# =============================================================================
# MAIN
# =============================================================================
def main() -> None:
    init_session_state()
    start_sync_thread()

    try:
        logged_in = bool(getattr(st.user, "is_logged_in", False))
    except Exception:
        logged_in = False

    if not logged_in:
        render_login_page()
        return

    start_resource_monitor()
    inject_custom_css()

    # Pre-warm YOLO model and ICE/TURN servers in background so camera starts immediately
    if is_yolo_model_available() and st.session_state.get("yolo_detector") is None:
        st.session_state.yolo_detector = YOLOFireSmokeDetector()
    if st.session_state.get("use_webrtc"):
        get_ice_servers()

    if st.session_state.active_page == "Export Reports":
        st.session_state.active_page = "Data Logs"

    render_sidebar_nav()

    page = st.session_state.active_page

    if page == "Dashboard":
        render_dashboard_page()
    elif page == "Analytics":
        render_analytics_page()
    elif page == "Data Logs":
        render_data_logs_page()
    else:
        st.session_state.active_page = "Dashboard"
        render_dashboard_page()


if __name__ == "__main__":
    main()





