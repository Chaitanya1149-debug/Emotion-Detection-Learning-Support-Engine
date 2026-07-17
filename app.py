"""
app.py
======
AI-Driven Emotion Detection & Personalized Learning Support Platform.

Main Streamlit entry point. Run with:

    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from analytics.analytics_engine import build_model_agreement_gauge, save_analytics_snapshot
from config.settings import settings
from services.csv_manager import get_csv_manager
from services.emotion_detector import get_detector
from services.gemini_engine import get_gemini_engine
from utils.logger import get_logger
from utils.text_preprocessing import validate_input_text

logger = get_logger(__name__)

# ====================================================================== #
# Page configuration
# ====================================================================== #
st.set_page_config(
    page_title="AI Learning Assistant | Emotion-Aware Support",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

EMOTION_EMOJI = {
    "Bored": "😐",
    "Confident": "💪",
    "Confused": "😕",
    "Curious": "🤔",
    "Frustrated": "😤",
}

FIELDS = [
    "General", "Computer Science", "Mathematics", "Physics", "Chemistry",
    "Biology", "Engineering", "Economics", "History", "Languages", "Other",
]


# ====================================================================== #
# Cached resource loading
# ====================================================================== #
@st.cache_resource(show_spinner="Loading emotion detection models...")
def load_detector():
    return get_detector()


@st.cache_resource(show_spinner=False)
def load_gemini():
    return get_gemini_engine()


@st.cache_resource(show_spinner=False)
def load_csv_manager():
    return get_csv_manager()


detector = load_detector()
gemini = load_gemini()
csv_manager = load_csv_manager()


# ====================================================================== #
# Session state initialization
# ====================================================================== #
def init_session_state() -> None:
    defaults = {
        "current_result": None,
        "current_gemini": None,
        "problem_text": "",
        "student_field": "General",
        "run_count": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# ====================================================================== #
# Sidebar
# ====================================================================== #
def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("## 🎓 AI Learning Assistant")
        st.caption("Emotion-aware academic support")

        st.markdown("---")
        st.markdown("### ⚙️ Model Backend Status")
        status = detector.status
        for name, label in (("classical", "Classical (TF-IDF+LogReg)"),
                             ("bilstm", "BiLSTM"), ("bert", "BERT")):
            active = getattr(status, name)
            icon = "🟢" if active else "🔴"
            st.markdown(f"{icon} **{label}**")
            if not active and name in status.reasons:
                st.caption(status.reasons[name])

        st.markdown("---")
        gemini_icon = "🟢" if gemini.is_live else "🟡"
        gemini_label = "Live Gemini API" if gemini.is_live else "Fallback templates (no API key)"
        st.markdown(f"### 🤖 Gemini Engine\n{gemini_icon} {gemini_label}")

        st.markdown("---")
        st.markdown("### 📄 Navigation")
        st.page_link("app.py", label="🏠 Emotion Analysis", disabled=True)
        st.page_link("pages/1_📊_Analytics.py", label="📊 Analytics Dashboard")
        st.page_link("pages/2_📜_History.py", label="📜 Session History")

        st.markdown("---")
        with st.expander("ℹ️ About this project"):
            st.write(
                "This platform detects learner emotions from free-text descriptions "
                "of study challenges, compares BiLSTM and BERT model predictions, and "
                "generates empathetic, actionable guidance via Google Gemini."
            )


# ====================================================================== #
# Analysis form
# ====================================================================== #
def render_analysis_form() -> None:
    st.markdown("## 📝 Describe Your Study Challenge")

    col1, col2 = st.columns([3, 1])
    with col1:
        text = st.text_area(
            "What's going on with your studies right now?",
            value=st.session_state["problem_text"],
            height=140,
            placeholder="e.g. I've been stuck on this recursion problem for an hour and nothing I try works...",
            key="problem_text_input",
        )
    with col2:
        field = st.selectbox("Field of study", FIELDS, key="field_select")
        st.write("")
        run_clicked = st.button("🚀 Run Analysis", type="primary", use_container_width=True)
        clear_clicked = st.button("🗑️ Clear", use_container_width=True)

    if clear_clicked:
        st.session_state["problem_text"] = ""
        st.session_state["current_result"] = None
        st.session_state["current_gemini"] = None
        st.rerun()

    if run_clicked:
        is_valid, error_msg = validate_input_text(text)
        if not is_valid:
            st.error(error_msg)
            return

        with st.spinner("Analyzing emotional signals across models..."):
            try:
                result = detector.analyze(text, student_field=field)
            except Exception as exc:
                logger.exception("Analysis failed")
                st.error(f"Analysis failed: {exc}")
                return

        with st.spinner("Generating personalized guidance..."):
            gem = gemini.generate_response(
                raw_text=text,
                primary_emotion=result["primary_emotion"],
                primary_confidence=result["primary_confidence"],
                secondary_emotion=result["secondary_emotion"] or None,
                student_field=field,
            )

        st.session_state["current_result"] = result
        st.session_state["current_gemini"] = gem
        st.session_state["problem_text"] = text
        st.session_state["student_field"] = field
        st.session_state["run_count"] += 1

        # Persist
        csv_manager.log_prediction(result)
        history_record = {**result, "gemini_response": gem["text"], "gemini_source": gem["source"]}
        csv_manager.log_history(history_record)
        full_log_df = csv_manager.load_prediction_logs()
        save_analytics_snapshot(full_log_df)


# ====================================================================== #
# Results rendering
# ====================================================================== #
def render_emotion_card(label: str, confidence: float, is_primary: bool) -> None:
    emoji = EMOTION_EMOJI.get(label, "❓")
    border = "3px solid #7C4DFF" if is_primary else "1px solid #333"
    tag = "PRIMARY" if is_primary else "SECONDARY"
    st.markdown(
        f"""
        <div style="border:{border}; border-radius:12px; padding:16px; text-align:center; margin-bottom:8px;">
            <div style="font-size:12px; opacity:0.6; letter-spacing:1px;">{tag}</div>
            <div style="font-size:40px;">{emoji}</div>
            <div style="font-size:20px; font-weight:600;">{label}</div>
            <div style="font-size:14px; opacity:0.8;">{confidence:.1%} confidence</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_results() -> None:
    result = st.session_state["current_result"]
    gem = st.session_state["current_gemini"]
    if result is None:
        st.info("Run an analysis above to see emotion detection results and personalized guidance.")
        return

    st.markdown("---")
    st.markdown("## 🎯 Detection Results")

    card_cols = st.columns([1, 1, 2])
    with card_cols[0]:
        render_emotion_card(result["primary_emotion"], result["primary_confidence"], is_primary=True)
    with card_cols[1]:
        if result["secondary_emotion"]:
            render_emotion_card(result["secondary_emotion"], result["secondary_confidence"], is_primary=False)
        else:
            st.markdown(
                "<div style='opacity:0.5; text-align:center; padding-top:40px;'>No strong secondary emotion detected</div>",
                unsafe_allow_html=True,
            )
    with card_cols[2]:
        st.markdown("#### 🤖 Personalized Guidance")
        source_badge = "✅ Live Gemini" if gem["source"] == "gemini" else "📋 Fallback template"
        st.caption(source_badge)
        st.write(gem["text"])
        if st.button("🔄 Regenerate Response"):
            with st.spinner("Regenerating..."):
                new_gem = gemini.generate_response(
                    raw_text=result["raw_text"],
                    primary_emotion=result["primary_emotion"],
                    primary_confidence=result["primary_confidence"],
                    secondary_emotion=result["secondary_emotion"] or None,
                    student_field=result["student_field"],
                    regenerate=True,
                )
            st.session_state["current_gemini"] = new_gem
            st.rerun()

    st.markdown("---")
    st.markdown("## 🔬 Side-by-Side Model Comparison")
    model_cols = st.columns(3)
    model_info = [
        ("Classical (TF-IDF + LogReg)", result["classical_prediction"], result["classical_probabilities"]),
        ("BiLSTM", result["bilstm_prediction"], result["bilstm_probabilities"]),
        ("BERT", result["bert_prediction"], result["bert_probabilities"]),
    ]
    for col, (name, pred, probs) in zip(model_cols, model_info):
        with col:
            st.markdown(f"**{name}**")
            if pred is None:
                st.warning("Backend unavailable")
            else:
                st.markdown(f"{EMOTION_EMOJI.get(pred, '')} **{pred}**")
                for label, p in sorted(probs.items(), key=lambda kv: kv[1], reverse=True):
                    st.progress(min(max(p, 0.0), 1.0), text=f"{label}: {p:.1%}")

    agreement_text = "✅ All active models agree" if result["model_agreement"] else "⚠️ Models disagree"
    st.markdown(f"**Model Agreement:** {agreement_text}")
    st.caption(f"Inference time: {result['inference_time_ms']} ms · Active backends: {', '.join(result['active_backends'])}")


# ====================================================================== #
# Main
# ====================================================================== #
def main() -> None:
    render_sidebar()
    st.title("🎓 AI-Driven Emotion Detection & Personalized Learning Support")
    st.caption(
        "Describe a study challenge in your own words — the platform detects your emotional "
        "state and responds with empathetic, actionable guidance."
    )
    render_analysis_form()
    render_results()


if __name__ == "__main__":
    main()
