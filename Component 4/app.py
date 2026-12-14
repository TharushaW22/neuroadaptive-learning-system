# app.py
import numpy as np                      
import streamlit as st

from schemas import (CognitiveState, StudentTraits, LearningStyle, Interest,
                     Goal, Prior, Motivation, Emotion, EvaluationSignal)
from policy_service import PolicyService
from llm.prompts import build_messages
from llm.client import chat, LLMUnavailable
from comparison import run as run_comparison
from config import Config
from topic_bank import (TOPIC_KEYWORDS, TOPIC_QUESTION_BANK, detect_topic, 
                        session_topic_hint, generate_posttest_with_llm)

try:
    from student_profile import PRIOR_SCALAR
except ImportError:
    PRIOR_SCALAR = {"Beginner": 0.0, "Intermediate": 0.5, "Advanced": 1.0}

def pre_score_from_prior(prior_value: str) -> float:
    """Beginner -> 30, Intermediate -> 55, Advanced -> 80."""
    return 30.0 + PRIOR_SCALAR[prior_value] * 50.0


# ============================================================
# PAGE SETUP
# ============================================================
st.set_page_config(page_title=Config.APP_TITLE, page_icon="🧠",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ---- MAIN BACKGROUND ---- */
    .stApp {
        background: #FFFFFF;
        color: #1E293B;
    }

    /* ---- SIDEBAR ---- */
    [data-testid="stSidebar"] {
        background: #F8FAFC;
        border-right: 1px solid #E2E8F0;
    }
    [data-testid="stSidebar"] * {
        color: #1E293B;
    }

    /* ---- HEADINGS ---- */
    h1 {
        color: #1E293B !important;
        font-weight: 800 !important;
        font-size: 2rem !important;
        letter-spacing: -0.02em;
    }
    h2, h3 {
        color: #1E293B !important;
        font-weight: 700 !important;
    }

    /* ---- BODY TEXT ---- */
    p, span, label, div {
        color: #1E293B;
    }

    /* ---- BUTTONS ---- */
    .stButton > button {
        background: linear-gradient(135deg, #4F46E5 0%, #4338CA 100%);
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px;
        padding: 10px 20px;
        font-weight: 600;
        font-size: 15px;
        transition: all 0.2s ease;
        width: 100%;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(79, 70, 229, 0.35);
    }
    .stButton > button:focus {
        outline: none;
        box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.25);
    }

    /* ---- CHAT MESSAGES ---- */
    [data-testid="stChatMessage"] {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 16px;
        margin-bottom: 12px;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: #EEF2FF;
        border-color: #C7D2FE;
    }
    [data-testid="stChatMessage"] * {
        color: #1E293B !important;
    }

    /* ---- CHAT INPUT ---- */
    [data-testid="stChatInput"] {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 12px;
    }
    [data-testid="stChatInput"] textarea {
        color: #1E293B !important;
        background: #FFFFFF !important;
    }

    /* ---- METRICS ---- */
    [data-testid="stMetric"] {
        background: #F1F5F9;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 14px;
    }
    [data-testid="stMetricLabel"] {
        color: #64748B !important;
        font-weight: 500;
    }
    [data-testid="stMetricValue"] {
        color: #1E293B !important;
        font-weight: 700;
    }

    /* ---- FORMS AND INPUTS ---- */
    .stTextInput input,
    .stNumberInput input,
    .stSelectbox div[data-baseweb="select"] > div {
        background: #FFFFFF !important;
        color: #1E293B !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px;
    }

    /* ---- SLIDERS ---- */
    .stSlider [data-baseweb="slider"] div[role="slider"] {
        background: #4F46E5 !important;
    }
    .stSlider [data-testid="stTickBar"] {
        color: #64748B;
    }

    /* ---- ALERTS (info, success, warning, error) ---- */
    [data-testid="stAlert"] {
        border-radius: 10px;
        border: 1px solid #E2E8F0;
    }
    [data-testid="stAlert"] * {
        color: #1E293B !important;
    }

    /* ---- EXPANDERS ---- */
    [data-testid="stExpander"] {
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        background: #FFFFFF;
    }
    [data-testid="stExpander"] summary {
        color: #1E293B !important;
        font-weight: 600;
    }

    /* ---- PROGRESS BAR ---- */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #4F46E5, #6366F1) !important;
    }

    /* ---- DIVIDER ---- */
    hr {
        border-color: #E2E8F0 !important;
    }

    /* ============================================================
       CUSTOM CHIPS — light background, dark text for readability
       ============================================================ */
    .chip {
        display: inline-block;
        padding: 5px 12px;
        border-radius: 16px;
        font-size: 12px;
        font-weight: 600;
        margin: 2px 6px 2px 0;
        border: 1px solid transparent;
    }
    .strategy-chip {
        background: #DBEAFE;
        color: #1E40AF;
        border-color: #93C5FD;
    }
    .prompt-chip {
        background: #D1FAE5;
        color: #065F46;
        border-color: #6EE7B7;
    }
    .algo-chip {
        background: #EDE9FE;
        color: #5B21B6;
        border-color: #C4B5FD;
    }

    /* ---- CARDS ---- */
    .card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 18px;
        margin: 12px 0;
        color: #1E293B;
    }
    .card-info {
        background: #EFF6FF;
        border-color: #BFDBFE;
    }
    .card-success {
        background: #ECFDF5;
        border-color: #A7F3D0;
    }
    .card-warning {
        background: #FFFBEB;
        border-color: #FDE68A;
    }

    /* ---- CODE ---- */
    code {
        background: #F1F5F9;
        color: #1E293B;
        padding: 2px 6px;
        border-radius: 4px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.9em;
    }

    /* ---- HIDE STREAMLIT CHROME ---- */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# SESSION STATE
# ============================================================
if "svc" not in st.session_state:
    st.session_state.svc = PolicyService()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "traits" not in st.session_state:
    st.session_state.traits = None
if "pre_score" not in st.session_state:
    st.session_state.pre_score = None
if "posttest_open" not in st.session_state:
    st.session_state.posttest_open = False
if "posttest_questions" not in st.session_state:
    st.session_state.posttest_questions = None
if "posttest_topic" not in st.session_state:
    st.session_state.posttest_topic = None
if "posttest_topic_name" not in st.session_state:
    st.session_state.posttest_topic_name = None
if "last_decision" not in st.session_state:
    st.session_state.last_decision = None
if "last_state" not in st.session_state:
    st.session_state.last_state = None
if "comparison_done" not in st.session_state:
    st.session_state.comparison_done = False
if "winner_name" not in st.session_state:
    st.session_state.winner_name = None
if "interactions" not in st.session_state:
    st.session_state.interactions = 0

# ✅ NEW — Objective cognitive load (EEG Workload Delta)
if "baseline_workload_samples" not in st.session_state:
    st.session_state.baseline_workload_samples = []   # first 2 readings
if "workload_start" not in st.session_state:
    st.session_state.workload_start = None
if "workload_end" not in st.session_state:
    st.session_state.workload_end = None
if "workload_delta" not in st.session_state:
    st.session_state.workload_delta = None


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("## 🧠 MD-AP2L")
    st.caption("Multi-Dimensional Adaptive Pedagogical Policy Learning · J26-DS-333")
    st.caption(f"`{Config.summary()}`")
    st.divider()

    # ---- Profile ----
    st.subheader("1️⃣ Learner Profile")
    with st.form("questionnaire"):
        style = st.selectbox("How do you learn best?", [e.value for e in LearningStyle])
        interest = st.selectbox("What interests you most?", [e.value for e in Interest])
        goal = st.selectbox("Main goal for learning?", [e.value for e in Goal])
        prior = st.selectbox("How much do you already know?", [e.value for e in Prior])
        motivation = st.selectbox("Motivation right now?", [e.value for e in Motivation])
        emotion = st.selectbox("How are you feeling now?", [e.value for e in Emotion])
        saved = st.form_submit_button("💾 Save profile")

    if saved:
        st.session_state.traits = StudentTraits(
            style=LearningStyle(style), interest=Interest(interest),
            goal=Goal(goal), prior=Prior(prior),
            motivation=Motivation(motivation), emotion=Emotion(emotion))
        st.session_state.pre_score = pre_score_from_prior(prior)
        st.success("Profile saved.")
        st.info(
            f"📊 Prior knowledge: **{prior}** "
            f"(scalar = {PRIOR_SCALAR[prior]:.2f}) → "
            f"estimated pre-test score: **{st.session_state.pre_score:.0f}%**"
        )

    if st.session_state.traits is None:
        st.warning("⚠️ Save your profile before chatting.")
    else:
        st.caption(f"Pre-test baseline: **{st.session_state.pre_score:.0f}%** (from PRIOR_SCALAR)")

    st.divider()

    # ---- Cognitive state ----
    st.subheader("2️⃣ Cognitive State")
    st.caption("**SIMULATED** — from Components 1 & 2 (EEG + CV) in the full system.")
    attention = st.slider("🎯 Attention", 0.0, 1.0, 0.65, 0.05)
    fatigue   = st.slider("😴 Fatigue",   0.0, 1.0, 0.70, 0.05)
    confusion = st.slider("🤔 Confusion", 0.0, 1.0, 0.80, 0.05)
    readiness = st.slider("📚 Readiness", 0.0, 1.0, 0.40, 0.05)
    workload  = st.slider("📊 Workload",  0.0, 1.0, 0.55, 0.05)

    st.divider()

    # ---- Session status + post-test trigger ----
    st.subheader("3️⃣ Session Status")
    st.metric("💬 Interactions", st.session_state.interactions)

    # ✅ NEW — live preview of the objective baseline
    if st.session_state.baseline_workload_samples:
        st.caption(
            f"🧠 Baseline workload (first 2 readings): "
            f"**{np.mean(st.session_state.baseline_workload_samples):.2f}**"
        )

    current_topic = detect_topic(st.session_state.messages)
    if current_topic != "general":
        st.caption(f"Detected topic: **{TOPIC_QUESTION_BANK[current_topic]['name']}**")

    if st.session_state.interactions > 0 and not st.session_state.posttest_open:
        st.markdown("**Finished studying?**")
        if st.button("✅ Take the post-test"):
            topic = detect_topic(st.session_state.messages)
            if topic != "general":
                st.session_state.posttest_topic = topic
                st.session_state.posttest_questions = TOPIC_QUESTION_BANK[topic]["questions"]
                st.session_state.posttest_topic_name = TOPIC_QUESTION_BANK[topic]["name"]
            else:
                with st.spinner("Preparing post-test for your session topic..."):
                    generated = generate_posttest_with_llm(st.session_state.messages)
                st.session_state.posttest_topic = "custom"
                st.session_state.posttest_questions = generated["questions"]
                st.session_state.posttest_topic_name = generated["name"]
            st.session_state.posttest_open = True
            st.rerun()
    elif st.session_state.posttest_open:
        st.info("Post-test is open — see the main panel.")

    st.divider()

    # ---- Algorithm comparison ----
    st.subheader("4️⃣ Algorithm Comparison")
    if not st.session_state.comparison_done:
        if st.button("▶ Run 4-Algorithm Comparison"):
            with st.spinner("Running comparison (10 seeds × 400 contexts)..."):
                result = run_comparison(save_dir="results")
                st.session_state.comparison_done = True
                st.session_state.winner_name = result["winner"]
            st.success(f"Winner (computed): {result['winner']}")
    else:
        st.success(f"Winner (computed): {st.session_state.winner_name}")

    st.divider()
    if st.button("🗑 Clear conversation"):
        st.session_state.messages = []
        st.session_state.last_decision = None
        st.session_state.posttest_open = False
        st.session_state.posttest_questions = None
        st.session_state.posttest_topic = None
        st.session_state.posttest_topic_name = None
        st.session_state.interactions = 0
        #  — reset workload-delta tracking
        st.session_state.baseline_workload_samples = []
        st.session_state.workload_start = None
        st.session_state.workload_end = None
        st.session_state.workload_delta = None
        st.rerun()


# ============================================================
# MAIN
# ============================================================
st.title("🧬 MD-AP2L — Adaptive Tutor")
st.caption("Chat with a tutor that adapts its teaching strategy to *how you feel* and *who you are*.")

if st.session_state.traits is None:
    st.info("👈 Complete the questionnaire in the sidebar to begin.")
    st.stop()

# Chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "meta" in msg:
            m = msg["meta"]
            st.markdown(
                f"<span class='algo-chip'>🤖 {m['algorithm']}</span>"
                f"<span class='strategy-chip'>🎯 #{m['strategy']}</span>"
                f"<span class='prompt-chip'>📝 {m['prompt']}</span>",
                unsafe_allow_html=True)
            with st.expander("Why this decision?"):
                st.markdown(m["rationale"])

# Chat input (unless post-test is open)
if not st.session_state.posttest_open:
    user_input = st.chat_input("Ask a question, e.g. 'Explain red blood cells'")

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        state = CognitiveState(
            attention=attention, fatigue=fatigue,
            confusion=confusion, readiness=readiness, workload=workload)
        st.session_state.last_state = state

        # capture the baseline workload (first 2 readings = "first 2 minutes")
        if len(st.session_state.baseline_workload_samples) < 2:
            st.session_state.baseline_workload_samples.append(float(state.workload))

        with st.chat_message("assistant"):
            with st.spinner("Selecting strategy + prompt..."):
                decision = st.session_state.svc.decide(state, st.session_state.traits)

                # --- SAFETY OVERRIDE (TWO-WAY) ---
                from expert_rules import expert_strategy, expert_prompt
                from schemas import Strategy

                override_reason = None

                # RULE 1: Prevent bad breaks (Student is awake)
                if decision["strategy"] == "break" and state.fatigue < 0.4:
                    best_enum = expert_strategy(state, st.session_state.traits)
                    decision["strategy"] = best_enum.value
                    decision["prompt"] = expert_prompt(best_enum)
                    override_reason = f"⚠️ **Safety Override:** The Bandit chose #break, but your fatigue is only {state.fatigue:.2f}. Forced to expert rule: **#{best_enum.value}**."

                # RULE 2: Force a break (Student is exhausted)
                elif state.fatigue >= 0.70 and decision["strategy"] != "break":
                    best_enum = Strategy.BREAK
                    decision["strategy"] = best_enum.value
                    decision["prompt"] = expert_prompt(best_enum)
                    override_reason = f"⚠️ **Safety Override:** Your fatigue is critically high ({state.fatigue:.2f}). The system ignored the Bandit and forced a **#break** to protect your cognitive health."

                # Apply the reason to the UI if an override happened
                if override_reason:
                    decision["rationale"] = override_reason

            st.session_state.last_decision = decision

            history = st.session_state.messages[:-1]
            topic_anchor = session_topic_hint(history)

            # If the current message is a short follow-up, anchor it to the topic
            current_user = user_input
            if topic_anchor and len(user_input.split()) <= 6:
                current_user = (
                    f"{user_input}\n\n"
                    f"(Note: this is a follow-up to our conversation that started with: "
                    f"\"{topic_anchor}\". Stay on that topic.)"
                )

            messages = build_messages(
                state, st.session_state.traits,
                decision["strategy"], decision["prompt"],
                topic=current_user,
                history=history,
            )

            try:
                with st.spinner("LLM is generating…"):
                    content, backend_used = chat(messages)
                st.caption(f"Backend used: **{backend_used}**")
            except LLMUnavailable as e:
                content = None
                st.error(
                    "**LLM UNAVAILABLE**\n\n"
                    "Fix:\n"
                    "1. Ensure Ollama is running (`ollama serve`) OR\n"
                    "2. Set `GROQ_API_KEY` in `.env`\n\n"
                    f"Details: {e}")

            if content is not None:
                st.markdown(
                    f"<span class='algo-chip'>🤖 {st.session_state.winner_name or 'linucb'}</span>"
                    f"<span class='strategy-chip'>🎯 #{decision['strategy']}</span>"
                    f"<span class='prompt-chip'>📝 {decision['prompt']}</span>",
                    unsafe_allow_html=True)
                st.markdown(content)
                with st.expander("Why this decision?"):
                    st.markdown(decision["rationale"])
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": content,
                    "meta": {
                        "algorithm": st.session_state.winner_name or "linucb",
                        "strategy": decision["strategy"],
                        "prompt": decision["prompt"],
                        "rationale": decision["rationale"],
                    }})
                st.session_state.interactions += 1
                st.rerun()

    if st.session_state.interactions > 0:
        st.caption("💡 Tip: Keep asking questions. When you're done, click **✅ Take the post-test** in the sidebar.")
    else:
        st.caption("💡 Tip: Try 'Explain red blood cells' or 'What is DNA?'")

# ============================================================
# POST-TEST
# ============================================================
if st.session_state.posttest_open:
    st.divider()
    topic_name = st.session_state.posttest_topic_name or "General biology"
    st.subheader(f"📊 Post-Test — {topic_name}")
    st.caption(f"Pre-test baseline (from PRIOR_SCALAR): **{st.session_state.pre_score:.0f}%**")

    questions = st.session_state.posttest_questions or TOPIC_QUESTION_BANK["general"]["questions"]

    with st.form("posttest"):
        answers = []
        for i, item in enumerate(questions):
            st.markdown(f"**Q{i+1}.** {item['q']} *({item.get('bloom', 'Remember')} level)*")
            ans = st.radio(f"Q{i+1}", item["options"], key=f"pt_q{i}",
                           label_visibility="collapsed")
            answers.append(ans)
            st.markdown("")

        c1, c2 = st.columns(2)
        with c1:
            submitted = st.form_submit_button("✅ Submit post-test")
        with c2:
            skip = st.form_submit_button("⏭ Skip (no update)")

    if submitted:
        # 1. Standard Calculation
        correct = sum(1 for i, item in enumerate(questions)
                      if answers[i] == item["correct"])
        post_score = correct / len(questions) * 100

        # 2. Bloom's Taxonomy Weighted Calculation
        bloom_weights = {"Remember": 1, "Understand": 1, "Apply": 2, "Analyze": 3, "Evaluate": 3, "Create": 4}
        total_bloom_weight = sum(bloom_weights.get(q.get("bloom", "Remember"), 1) for q in questions)
        earned_bloom_weight = sum(
            bloom_weights.get(q.get("bloom", "Remember"), 1) 
            for i, q in enumerate(questions) if answers[i] == q["correct"]
        )
        bloom_post_score = (earned_bloom_weight / total_bloom_weight) * 100

        # objective cognitive load (EEG Workload Delta)
        workload_delta = None
        if st.session_state.baseline_workload_samples:
            workload_start = float(np.mean(st.session_state.baseline_workload_samples))
            workload_end   = float(workload)
            workload_delta = workload_end - workload_start
            st.session_state.workload_start = workload_start
            st.session_state.workload_end   = workload_end
            st.session_state.workload_delta = workload_delta

        # Compute signals (Pass the new bloom_post_score)
        sig = EvaluationSignal(
            pre_score=st.session_state.pre_score,
            post_score=post_score,
            bloom_post_score=bloom_post_score, # Pass it here
            workload_start=st.session_state.workload_start,
            workload_end=st.session_state.workload_end,
            workload_delta=workload_delta,
        ).compute()

        st.success(
            f"**Raw Post-test Score:** {post_score:.0f}% ({correct}/{len(questions)}) | "
            f"**Raw Learning gain:** {sig.learning_gain:.2f} | "
            f"**Normalized gain:** {sig.normalized_gain:.2f}"
        )
        
        #  Display Bloom's Result
        st.info(
            f"🧠 **Bloom's Weighted Score:** {bloom_post_score:.0f}% | "
            f"**Bloom's Depth Gain:** {sig.bloom_depth_gain:.2f}\n\n"
            f"*(Higher weight given to Apply/Analyze questions to reward deep learning)*"
        )

        # display the objective cognitive-load change
        if workload_delta is not None:
            if workload_delta < 0:
                st.success(
                    f"🧠 **EEG Workload Delta = {workload_delta:+.2f}** "
                    f"(start {st.session_state.workload_start:.2f} → "
                    f"end {st.session_state.workload_end:.2f}) — "
                    f"Load **decreased** after learning."
                )
            elif workload_delta > 0:
                st.warning(
                    f"🧠 **EEG Workload Delta = {workload_delta:+.2f}** "
                    f"(start {st.session_state.workload_start:.2f} → "
                    f"end {st.session_state.workload_end:.2f}) — "
                    f"Load **increased** after learning."
                )
            else:
                st.info(
                    f"🧠 **EEG Workload Delta = {workload_delta:+.2f}** "
                    f"(start {st.session_state.workload_start:.2f} → "
                    f"end {st.session_state.workload_end:.2f}) — "
                    f"Workload unchanged."
                )

        d = st.session_state.last_decision
        s = st.session_state.last_state
        if d and s:
            st.session_state.svc.feedback(
                s, st.session_state.traits,
                d["strategy"], d["prompt"], sig.learning_gain)
            st.info("Policy updated — the system will adapt better next time.")

        st.session_state.posttest_open = False
        st.session_state.posttest_questions = None
        st.session_state.posttest_topic = None
        st.session_state.posttest_topic_name = None

        if post_score >= 66:
            st.balloons()
            st.success("🎉 Great job on the post-test!")
        elif post_score > 0:
            st.info("👍 Good effort. The tutor will adapt to help you better next time.")
        else:
            st.warning("📚 It looks like the topic was tough. The system has logged this to improve future sessions.")

    if skip:
        st.session_state.posttest_open = False
        st.session_state.posttest_questions = None
        st.session_state.posttest_topic = None
        st.session_state.posttest_topic_name = None
        st.rerun()

# ============================================================
# DECISION TRACE
# ============================================================
with st.expander("🔍 Decision trace (last 10)"):
    if st.session_state.svc and st.session_state.svc.trace:
        st.json(st.session_state.svc.trace[-10:])
    else:
        st.caption("No decisions logged yet.")