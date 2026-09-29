"""Streamlit entry point for the motor-assessment research prototype."""

from __future__ import annotations

import time
import tempfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from assessment.session import SessionStore
from assessment.report import generate_pdf_report
from config import SESSION_DATA_DIR
from finger_tapping.feature_extractor import extract_tapping_features
from finger_tapping.filters import filter_signal
from finger_tapping.hand_tracker import HandTrackingUnavailableError
from finger_tapping.quality import assess_tracking_quality
from finger_tapping.signal_processing import derivative
from finger_tapping.tap_detector import detect_taps
from shape_drawing.feature_extractor import extract_drawing_features
from shape_drawing.exploration import summarize_drawing_dataset
from shape_drawing.predictor import ModelUnavailableError, load_drawing_model, predict_drawing

DISCLAIMER = (
    "This application is a research and educational prototype. It does not diagnose "
    "Parkinson's disease and does not replace evaluation by a qualified healthcare professional."
)


def main() -> None:
    st.set_page_config(page_title="Motor Assessment", page_icon="+", layout="wide")
    if "session_store" not in st.session_state:
        st.session_state.session_store = SessionStore(SESSION_DATA_DIR)
        st.session_state.session_id = st.session_state.session_store.create_session()
    st.title("Parkinson's Motor Assessment")
    st.caption(DISCLAIMER)
    st.caption(f"Session: `{st.session_state.session_id}`")
    page = st.sidebar.radio("Navigate", ["Home", "Finger Tapping", "Shape Drawing", "Complete Assessment", "Results", "Settings"])
    if page == "Home":
        _home()
    elif page == "Finger Tapping":
        _tapping()
    elif page == "Shape Drawing":
        _drawing()
    elif page == "Complete Assessment":
        _complete_assessment()
    elif page == "Results":
        _results()
    else:
        st.subheader("Settings")
        st.write("Measurement units remain normalized landmark or source trajectory units.")


def _home() -> None:
    st.subheader("Objective motor measurements")
    left, right = st.columns(2)
    left.metric("Finger tapping", "Ready")
    right.metric("Shape drawing", "Ready")
    st.write("Use the navigation panel to analyze a trajectory or connect a local webcam.")


def _tapping() -> None:
    st.subheader("Finger Tapping")
    _show_hand_assessment_status()
    selected_hand = st.selectbox("Hand", ["Right", "Left"])
    handedness_mode = st.selectbox(
        "Camera handedness",
        ["Corrected for this camera", "Use raw MediaPipe labels"],
        help="Your sample images use the corrected camera orientation. Change this only if the detected label is reversed.",
    )
    input_is_mirrored = handedness_mode == "Use raw MediaPipe labels"
    st.write(f"Keep your {selected_hand.lower()} hand visible and tap thumb to index for up to 10 seconds.")
    _live_tapping(selected_hand, input_is_mirrored)
    st.divider()
    st.caption("Offline fallback")
    uploaded = st.file_uploader("Recorded tapping signal", type=["csv"])
    if uploaded is None:
        return
    frame = pd.read_csv(uploaded)
    required = {"timestamp", "normalized_distance"}
    if not required.issubset(frame.columns):
        st.error("CSV must contain timestamp and normalized_distance columns.")
        return
    timestamps = frame["timestamp"].to_numpy(dtype=float)
    distance = frame["normalized_distance"].to_numpy(dtype=float)
    _show_tapping_analysis(timestamps, distance, hand=selected_hand, raw_signal=frame)


def _live_tapping(selected_hand: str, input_is_mirrored: bool) -> None:
    """Render browser webcam capture when streamlit-webrtc is available."""

    try:
        from streamlit_webrtc import WebRtcMode, webrtc_streamer
        from finger_tapping.webrtc import TappingFrameProcessor
    except ImportError:
        st.info("Live streaming is unavailable in this environment. Use the camera capture below to provide a webcam frame.")
        _camera_snapshot(selected_hand)
        return

    processor_key = f"tapping_processor_{selected_hand}_{input_is_mirrored}"
    if processor_key not in st.session_state:
        try:
            st.session_state[processor_key] = TappingFrameProcessor(
                selected_hand=selected_hand,
                input_is_mirrored=input_is_mirrored,
            )
        except HandTrackingUnavailableError as exc:
            st.error(str(exc))
            return

    processor = st.session_state[processor_key]
    st.markdown(
        """
        <style>
        div[data-testid="stWebRtc"] video,
        div[data-testid="stWebRtc"] iframe {
            max-width: 380px !important;
            max-height: 285px !important;
            border-radius: 8px !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    col_cam, col_info = st.columns([1, 1])
    with col_cam:
        webrtc_streamer(
            key=f"finger-tapping-{selected_hand.lower()}",
            mode=WebRtcMode.SENDRECV,
            video_frame_callback=processor.recv,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
    samples = processor.snapshot()
    with col_info:
        status_left, status_right = st.columns(2)
        status_left.metric("Recording status", processor.status)
        status_right.metric("Camera FPS", f"{processor.camera_fps:.1f}")
        if processor.wrong_hand_detected:
            st.warning(f"Wrong hand detected. Please position your {selected_hand} hand in front of the camera.")
        elif processor.detected_hands:
            st.caption(f"Detected hand: {', '.join(processor.detected_hands)}")
        if processor.last_error:
            st.warning(f"Tracking warning: {processor.last_error}")
        remaining = max(0.0, processor.max_duration_seconds - processor.elapsed_seconds)
        st.caption(f"Recorded {processor.elapsed_seconds:.1f}s / 10s | Remaining: {remaining:.1f}s | Valid frames: {len(samples)}")
        if processor.recording_complete:
            st.success("✅ 10-second recording finished!")
            if st.button("Start new recording", key=f"reset-{selected_hand}"):
                del st.session_state[processor_key]
                st.rerun()
        if len(samples) >= 3 and st.button("Analyze webcam recording", key=f"analyze-{selected_hand}"):
            _show_tapping_analysis(
                samples["timestamp"].to_numpy(dtype=float),
                samples["normalized_distance"].to_numpy(dtype=float),
                hand=selected_hand,
                raw_signal=samples,
                expected_frames=processor.recording_frames,
            )


def _camera_snapshot(selected_hand: str) -> None:
    """Use Streamlit's built-in camera control when WebRTC is unavailable."""

    snapshot = st.camera_input("Capture a hand frame")
    if snapshot is None:
        return
    image = cv2.imdecode(np.frombuffer(snapshot.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        st.error("The captured camera image could not be decoded.")
        return
    tracker_key = f"snapshot_tracker_{selected_hand}"
    if tracker_key not in st.session_state:
        try:
            from finger_tapping.hand_tracker import HandTracker

            st.session_state[tracker_key] = HandTracker(input_is_mirrored=False)
        except HandTrackingUnavailableError as exc:
            st.error(str(exc))
            return
    hands = st.session_state[tracker_key].process(image, time.time(), 1)
    selected = [hand for hand in hands if hand.handedness == selected_hand]
    if len(selected) == 1:
        from finger_tapping.measurement import normalized_thumb_index_distance

        raw, normalized = normalized_thumb_index_distance(selected[0])
        st.success(f"{selected_hand} hand detected")
        left, right = st.columns(2)
        left.metric("Raw landmark distance", f"{raw:.3f}")
        right.metric("Normalized distance", f"{normalized:.3f}")
    elif len(hands) == 0:
        st.warning(f"No hand detected. Show your {selected_hand.lower()} hand clearly to the camera.")
    else:
        st.warning(f"The selected {selected_hand.lower()} hand was not detected. Try again.")


def _show_tapping_analysis(
    timestamps,
    distance,
    *,
    hand: str,
    raw_signal: pd.DataFrame,
    expected_frames: int | None = None,
) -> None:
    try:
        filtered_distance = filter_signal(distance, method="moving_average", window=5)
        detection = detect_taps(timestamps, filtered_distance)
        index_points = None
        index_columns = ["index_x", "index_y", "index_z"]
        if set(index_columns).issubset(raw_signal.columns):
            index_points = raw_signal[index_columns].to_numpy(dtype=float)
        quality = assess_tracking_quality(
            timestamps,
            expected_frames=expected_frames or _expected_frame_count(raw_signal, len(timestamps)),
            valid_taps=len(detection.tap_times),
            signal=filtered_distance,
        )
        features = extract_tapping_features(timestamps, filtered_distance, detection, index_points=index_points)
    except ValueError as exc:
        st.error(str(exc))
        return
    st.metric("Tracking quality", quality.category)
    st.caption(
        f"Valid frames: {quality.valid_frames} | Missing frames: {quality.missing_frames} | "
        f"Effective FPS: {quality.effective_fps:.1f} | Continuity: {quality.continuity_percentage:.0f}% | "
        f"Valid taps: {quality.valid_taps} | Signal range: {quality.signal_range:.3f}"
    )
    if not quality.usable:
        st.error("Insufficient tracking quality. Please repeat the test.")
        return
    features.update(
        {
            "hand": hand,
            "test_duration": float(timestamps[-1] - timestamps[0]),
            "tracking_percentage": quality.detection_percentage,
            "effective_fps": quality.effective_fps,
            "tracking_quality": quality.category,
        }
    )
    st.metric("Tap count", features["tap_count"])
    st.dataframe(pd.DataFrame([features]), use_container_width=True)
    stored_signal = raw_signal.copy()
    stored_signal["filtered_distance"] = filtered_distance
    if index_points is not None:
        vector_velocity = np.column_stack([derivative(timestamps, index_points[:, axis]) for axis in range(3)])
        stored_signal["index_velocity"] = np.linalg.norm(vector_velocity, axis=1)
        vector_acceleration = np.column_stack([derivative(timestamps, vector_velocity[:, axis]) for axis in range(3)])
        stored_signal["index_acceleration"] = np.linalg.norm(vector_acceleration, axis=1)
    st.session_state.session_store.save_tapping(
        st.session_state.session_id,
        hand,
        stored_signal,
        features,
    )
    st.download_button(
        "Download tapping features",
        data=pd.Series(features).to_json(indent=2),
        file_name=f"{hand.lower()}_tapping_features.json",
        mime="application/json",
    )
    st.download_button(
        "Download raw tapping signal",
        data=raw_signal.to_csv(index=False),
        file_name=f"{hand.lower()}_tapping_raw.csv",
        mime="text/csv",
    )
    _show_tapping_plots(timestamps, distance, filtered_distance, detection)


def _show_hand_assessment_status() -> None:
    """Show independent saved state for both hand assessments."""

    store = st.session_state.session_store
    session_id = st.session_state.session_id
    left, right = st.columns(2)
    for column, hand in ((left, "Left"), (right, "Right")):
        saved = store.has_tapping(session_id, hand)
        column.metric(f"{hand} hand assessment", "Saved" if saved else "Not completed")
        if saved:
            features = store.read_tapping_features(session_id, hand)
            column.caption(
                f"{features.get('tap_count', 0)} taps | "
                f"{features.get('tracking_quality', 'quality checked')}"
            )


def _show_hand_comparison() -> None:
    """Display saved left/right measurements without combining them clinically."""

    store = st.session_state.session_store
    session_id = st.session_state.session_id
    rows = []
    for hand in ("Left", "Right"):
        if store.has_tapping(session_id, hand):
            features = store.read_tapping_features(session_id, hand)
            rows.append(
                {
                    "hand": hand,
                    "tap_count": features.get("tap_count"),
                    "tap_frequency": features.get("tap_frequency"),
                    "mean_amplitude": features.get("mean_amplitude"),
                    "amplitude_cv": features.get("amplitude_cv"),
                    "peak_velocity": features.get("peak_velocity"),
                    "peak_acceleration": features.get("peak_acceleration"),
                    "iti_cv": features.get("iti_cv"),
                    "hesitation_count": features.get("hesitation_count"),
                }
            )
    if rows:
        st.dataframe(pd.DataFrame(rows).set_index("hand"), use_container_width=True)
    else:
        st.info("Complete a left-hand and/or right-hand tapping assessment to see saved results.")


def _expected_frame_count(raw_signal: pd.DataFrame, fallback: int) -> int:
    if "frame_number" not in raw_signal:
        return fallback
    frame_numbers = pd.to_numeric(raw_signal["frame_number"], errors="coerce").dropna()
    return int(frame_numbers.max() - frame_numbers.min() + 1) if len(frame_numbers) else fallback


def _show_tapping_plots(timestamps, raw_distance, filtered_distance, detection) -> None:
    """Render the required tapping views without coupling plots to extraction."""

    import plotly.graph_objects as go

    velocity = derivative(timestamps, filtered_distance)
    acceleration = derivative(timestamps, velocity)
    amplitude_figure = go.Figure()
    amplitude_figure.add_trace(go.Scatter(x=timestamps, y=raw_distance, name="Raw distance", opacity=0.45))
    amplitude_figure.add_trace(go.Scatter(x=timestamps, y=filtered_distance, name="Filtered distance"))
    tap_mask = np.isin(timestamps, detection.tap_times)
    amplitude_figure.add_trace(
        go.Scatter(x=timestamps[tap_mask], y=filtered_distance[tap_mask], mode="markers", name="Detected taps")
    )
    amplitude_figure.update_layout(title="Amplitude vs Time", xaxis_title="Time (s)", yaxis_title="Normalized distance")
    st.plotly_chart(amplitude_figure, use_container_width=True)

    velocity_figure = go.Figure(go.Scatter(x=timestamps, y=np.abs(velocity), name="Velocity"))
    velocity_figure.update_layout(title="Velocity vs Time", xaxis_title="Time (s)", yaxis_title="Absolute velocity")
    st.plotly_chart(velocity_figure, use_container_width=True)

    acceleration_figure = go.Figure(go.Scatter(x=timestamps, y=np.abs(acceleration), name="Acceleration"))
    acceleration_figure.update_layout(title="Acceleration vs Time", xaxis_title="Time (s)", yaxis_title="Absolute acceleration")
    st.plotly_chart(acceleration_figure, use_container_width=True)

    tap_numbers = np.arange(1, len(detection.amplitudes) + 1)
    if len(tap_numbers):
        tap_figure = go.Figure(go.Scatter(x=tap_numbers, y=detection.amplitudes, mode="lines+markers", name="Tap amplitude"))
        if len(tap_numbers) > 1:
            trend = np.polyfit(tap_numbers, detection.amplitudes, 1)
            tap_figure.add_trace(go.Scatter(x=tap_numbers, y=np.polyval(trend, tap_numbers), name="Amplitude trend"))
        tap_figure.update_layout(title="Tap Amplitude vs Tap Number", xaxis_title="Tap number", yaxis_title="Normalized amplitude")
        st.plotly_chart(tap_figure, use_container_width=True)

    if len(detection.tap_times) > 1:
        iti_figure = go.Figure(go.Bar(x=np.arange(1, len(detection.tap_times)), y=np.diff(detection.tap_times), name="ITI"))
        iti_figure.update_layout(title="Inter-Tap Interval", xaxis_title="Tap interval", yaxis_title="Seconds")
        st.plotly_chart(iti_figure, use_container_width=True)


def _drawing() -> None:
    st.subheader("Shape Drawing")
    uploaded = st.file_uploader("Trajectory CSV", type=["csv"])
    if uploaded is None:
        st.info("Upload a trajectory containing x, y, and timestamp columns.")
        return
    frame = pd.read_csv(uploaded)
    try:
        features = extract_drawing_features(frame)
    except ValueError as exc:
        st.error(str(exc))
        return
    st.dataframe(pd.DataFrame([features]), use_container_width=True)
    with st.expander("Dataset characteristics"):
        st.json(summarize_drawing_dataset(frame))
    model_upload = st.file_uploader("Optional serialized drawing model", type=["joblib", "pkl"], key="drawing-model")
    if model_upload is not None:
        try:
            with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as temporary:
                temporary.write(model_upload.getvalue())
                model = load_drawing_model(temporary.name)
            prediction = predict_drawing(model, features)
            st.info(f"Experimental model prediction: {prediction['prediction']}")
            if "probabilities" in prediction:
                st.json({"experimental_probabilities": prediction["probabilities"]})
        except ModelUnavailableError as exc:
            st.error(str(exc))
    st.session_state.session_store.save_drawing(st.session_state.session_id, features)
    st.download_button(
        "Download drawing features",
        data=pd.Series(features).to_json(indent=2),
        file_name="drawing_features.json",
        mime="application/json",
    )
    if {"x", "y"}.issubset(frame.columns):
        st.line_chart(frame.set_index("y")["x"])


def _complete_assessment() -> None:
    """Run independent left, right, and drawing inputs under one session."""

    st.subheader("Complete Assessment")
    st.write("Each assessment remains independent; no unsupported combined score is calculated.")
    for hand in ("Left", "Right"):
        uploaded = st.file_uploader(f"{hand} tapping CSV", type=["csv"], key=f"complete-{hand.lower()}-tapping")
        if uploaded is not None:
            frame = pd.read_csv(uploaded)
            if {"timestamp", "normalized_distance"}.issubset(frame.columns):
                if st.button(f"Analyze {hand} tapping", key=f"complete-analyze-{hand.lower()}"):
                    _show_tapping_analysis(
                        frame["timestamp"].to_numpy(dtype=float),
                        frame["normalized_distance"].to_numpy(dtype=float),
                        hand=hand,
                        raw_signal=frame,
                    )
            else:
                st.error(f"{hand} tapping CSV must contain timestamp and normalized_distance columns.")
    drawing = st.file_uploader("Shape drawing CSV", type=["csv"], key="complete-drawing")
    if drawing is not None and st.button("Analyze shape drawing", key="complete-analyze-drawing"):
        frame = pd.read_csv(drawing)
        try:
            features = extract_drawing_features(frame)
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.session_state.session_store.save_drawing(st.session_state.session_id, features)
            st.dataframe(pd.DataFrame([features]), use_container_width=True)


def _results() -> None:
    """Reopen artifacts saved during the current anonymous session."""

    st.subheader("Results")
    session_path = st.session_state.session_store.session_path(st.session_state.session_id)
    artifacts = sorted(path.name for path in session_path.iterdir())
    if not artifacts:
        st.info("No completed assessments are stored in this session.")
        return
    st.write("Stored session artifacts")
    st.subheader("Left vs Right")
    _show_hand_comparison()
    st.dataframe(pd.DataFrame({"file": artifacts}), use_container_width=True)
    for artifact in artifacts:
        if artifact.endswith(".json"):
            st.download_button(
                f"Download {artifact}",
                data=(session_path / artifact).read_text(encoding="utf-8"),
                file_name=artifact,
                mime="application/json",
                key=f"download-{artifact}",
            )
    report_path = session_path / "report.pdf"
    try:
        generate_pdf_report(session_path, report_path)
        st.download_button(
            "Download research PDF report",
            data=report_path.read_bytes(),
            file_name="motor_assessment_report.pdf",
            mime="application/pdf",
        )
    except (FileNotFoundError, RuntimeError) as exc:
        st.warning(f"PDF report unavailable: {exc}")


if __name__ == "__main__":
    main()
