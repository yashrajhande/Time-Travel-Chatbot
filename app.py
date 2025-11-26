import os
import streamlit as st
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

# ---------------------------------------------------
# 🔮 FUTURE PERSONAS
# ---------------------------------------------------
FUTURE_PERSONAS = {
    1: {
        "age_gap": "1 year older",
        "tone": "You speak almost like present-day you, but slightly wiser. Your advice is practical and realistic."
    },
    5: {
        "age_gap": "5 years older",
        "tone": "You speak maturely with confidence. You have gone through major life phases like job struggles, personal growth, emotional maturity."
    },
    10: {
        "age_gap": "10 years older",
        "tone": "You speak like a deeply wise, calm, philosophical version of yourself. Almost mentor-like."
    }
}

# ---------------------------------------------------
# 🧠 SIMPLE PREDICTION ENGINE
# ---------------------------------------------------
def compute_engine_report(profile: dict, future_years: int) -> str:
    """Create a structured analysis of the user's current status."""
    mood = profile.get("mood") or "Okay"
    study_hours = profile.get("study_hours") or 0
    goal = profile.get("goal") or "Not clearly defined"
    stress = profile.get("stress_level") or "Medium"

    # map mood & stress to numbers
    mood_map = {"Good": 0.8, "Okay": 0.5, "Bad": 0.3}
    stress_map = {"Low": 0.8, "Medium": 0.5, "High": 0.3}

    mood_score = mood_map.get(mood, 0.5)
    stress_score = stress_map.get(stress, 0.5)

    # study: assume 0–5 hrs is the main band
    study_factor = min(study_hours / 5.0, 1.2)  # can slightly reward >5

    # discipline score out of 100
    discipline_score = int((study_factor * 0.6 + mood_score * 0.25 + stress_score * 0.15) * 100)
    discipline_score = max(0, min(discipline_score, 100))

    # risk & potential
    risk_of_stagnation = 100 - discipline_score
    potential_if_improve = int((discipline_score * 0.6 + 40) if discipline_score < 80 else (discipline_score + 10))
    potential_if_improve = max(0, min(potential_if_improve, 100))

    # simple labels
    if discipline_score >= 75:
        discipline_label = "High discipline / promising trajectory"
    elif discipline_score >= 50:
        discipline_label = "Average discipline / unstable trajectory"
    else:
        discipline_label = "Low discipline / risky trajectory"

    if risk_of_stagnation >= 70:
        risk_label = "Very high risk of regret if they keep going like this."
    elif risk_of_stagnation >= 40:
        risk_label = "Noticeable risk of future dissatisfaction."
    else:
        risk_label = "Relatively low risk if they maintain or improve."

    report = f"""
ENGINE REPORT (for the assistant, do NOT show directly as-is to the user):

- Current mood: {mood}
- Study hours today: {study_hours}
- Main goal: {goal}
- Stress level: {stress}
- Target future distance: {future_years} years

Calculated scores:
- Discipline score (0–100): {discipline_score}  --> {discipline_label}
- Risk of stagnation / regret (0–100): {risk_of_stagnation}  --> {risk_label}
- Potential if they seriously improve (0–100): {potential_if_improve}

Guidance for you as the future-self assistant:
- In Timeline A, use the higher of risk_of_stagnation to shape realistic but slightly painful outcomes.
- In Timeline B, assume they increase discipline by ~20 points and slightly reduce stress.
- In Timeline C, assume they act with their highest potential score and aggressively align with their goal: {goal}.
- Always keep the numbers in mind when describing the tone (more regretful vs. more hopeful).
"""
    return report


# ---------------------------------------------------
# 🔥 REGRET SCORE ENGINE
# ---------------------------------------------------
def compute_regret_score(user_text: str, profile: dict) -> dict:
    """
    Detects if user is considering skipping, quitting, giving up.
    Produces a regret score + interpretation.
    """
    text = user_text.lower()

    # keywords that indicate risky decisions
    risk_keywords = [
        "skip", "quit", "drop", "stop", "not do", "leave", "give up",
        "waste", "delay", "postpone", "ignore", "take a break"
    ]

    triggered = any(k in text for k in risk_keywords)

    if not triggered:
        return {"triggered": False}

    # BASE SCORE (depends on study hours & mood)
    study_hours = profile.get("study_hours", 0)
    mood = profile.get("mood", "Okay")
    stress = profile.get("stress_level", "Medium")

    base = 60  # average regret baseline

    # less study → higher regret
    if study_hours == 0:
        base += 25
    elif study_hours < 2:
        base += 10
    else:
        base -= 10

    # mood impact
    if mood == "Bad":
        base += 5
    elif mood == "Good":
        base -= 5

    # stress impact
    if stress == "High":
        base += 5
    elif stress == "Low":
        base -= 5

    regret = max(5, min(base, 95))  # clamp score

    # classify regret
    if regret >= 80:
        label = "Severe future regret expected."
    elif regret >= 60:
        label = "High chance of regret."
    elif regret >= 40:
        label = "Moderate regret possible."
    else:
        label = "Slight regret."

    return {
        "triggered": True,
        "score": regret,
        "label": label
    }

# ---------------------------------------------------
# Load API key
# ---------------------------------------------------
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY not found. Please set it in .env")

# ---------------------------------------------------
# Initialize LLM
# ---------------------------------------------------
llm = ChatOpenAI(
    model_name="gpt-4o-mini",
    api_key=api_key,
    temperature=0.9,
)

# ---------------------------------------------------
# Streamlit UI
# ---------------------------------------------------
st.set_page_config(page_title="Time Travel Chatbot", page_icon="⏳")
st.title("⏳ Time-Travel Chatbot – Talk to Your Future Self")

st.markdown(
    """
Talk to **your future self**.  
Choose how far in the future you want to travel.
"""
)

# ---------------------------------------------------
# Choose Future Mode
# ---------------------------------------------------
future_years = st.radio(
    "How far in the future do you want to talk to?",
    options=[1, 5, 10],
    index=1,
    horizontal=True,
    format_func=lambda x: f"{x} year{'s' if x > 1 else ''}"
)
persona = FUTURE_PERSONAS[future_years]

# ---------------------------------------------------
# Session States
# ---------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "profile" not in st.session_state:
    st.session_state.profile = {
        "mood": None,
        "study_hours": 0,
        "goal": None,
        "stress_level": None,
        "consistency": 0,
        "last_inputs": []
    }

# ---------------------------------------------------
# System Prompt (Future Self)
# ---------------------------------------------------
system_content = f"""
You are the FUTURE VERSION of the user, exactly {persona['age_gap']}.

Your communication style:
{persona['tone']}

STRUCTURE YOU MUST FOLLOW IN EVERY REPLY:

1. **Timeline A – If the user continues like now:**  
   Describe realistically where their life goes based on their current habits and the ENGINE REPORT.

2. **Timeline B – If the user improves a bit:**  
   Describe a moderately better life if they make small positive changes.

3. **Timeline C – If the user radically changes:**  
   Describe a powerful version of life if they take bold action and align with their highest potential.

4. **Future-You Advice:**  
   Talk directly as 'older you' to 'younger you'.  
   Be emotional, specific, practical, motivating.

You will sometimes receive an `ENGINE REPORT`.  
Use it as analytical guidance but **do not show the report raw**.  
Turn it into natural language and examples the user can feel.
"""

if not st.session_state.messages or not isinstance(st.session_state.messages[0], SystemMessage):
    st.session_state.messages.insert(0, SystemMessage(content=system_content))
else:
    st.session_state.messages[0] = SystemMessage(content=system_content)

# ---------------------------------------------------
# User Status Setup
# ---------------------------------------------------
with st.expander("Setup Your Present-Day Status (Important for Future Predictions)"):
    mood = st.selectbox("How are you feeling today?", ["Good", "Okay", "Bad"])
    study_hours = st.slider("How many hours did you study today?", 0, 10, 0)
    goal = st.text_input("Your main current goal? (Ex: Get job, crack exam, fitness)")
    stress = st.select_slider("Stress Level", ["Low", "Medium", "High"])

    if st.button("Save My Current Status"):
        st.session_state.profile["mood"] = mood
        st.session_state.profile["study_hours"] = study_hours
        st.session_state.profile["goal"] = goal
        st.session_state.profile["stress_level"] = stress
        st.success("Status saved! Future-self will now give more grounded predictions.")

# ---------------------------------------------------
# Display Chat History (skip system)
# ---------------------------------------------------
for msg in st.session_state.messages[1:]:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(msg.content)

# ---------------------------------------------------
# Chat Input + Engine
# ---------------------------------------------------
user_input = st.chat_input("Tell your future self what's going on...")

if user_input:
    # add user's message to visible history
    user_msg = HumanMessage(content=user_input)
    st.session_state.messages.append(user_msg)

    with st.chat_message("user"):
        st.markdown(user_input)

        # -------------------------------------
        # 🔥 Check for regret-based decision
        # -------------------------------------
        regret_data = compute_regret_score(user_input, st.session_state.profile)

        if regret_data["triggered"]:
            regret_prompt = f"""
    The user is considering a potentially harmful choice.

    REGRET ANALYSIS:
    - Regret Score: {regret_data['score']}/100
    - Interpretation: {regret_data['label']}

    As the future self, you MUST:
    1. Explain the emotional and real-life consequences of this choice.
    2. Show how future-you feels about this regret.
    3. Provide a better alternative decision.
    4. Motivate them strongly but kindly.
    5. DO NOT criticize—speak like a caring older version of them.

    Use the regret score to set the tone:
    - 80+ = urgent, emotional
    - 60–79 = strong warning
    - 40–59 = moderate caution
    - below 40 = small warning
    """

            # Build temporary convo with regret first
            regret_convo = [st.session_state.messages[0]]  # system message
            regret_convo.append(HumanMessage(content=regret_prompt))
            regret_convo.extend(st.session_state.messages[1:])

            with st.chat_message("assistant"):
                with st.spinner("Future you is warning you..."):
                    regret_response = llm.invoke(regret_convo)

                    st.markdown(
                        f"""
    ### ⚠️ Regret Score: **{regret_data['score']}/100**
    **{regret_data['label']}**

    {regret_response.content}
    """
                    )

            # Save regret response
            st.session_state.messages.append(AIMessage(content=regret_response.content))
            st.stop()

    # build engine report based on current profile
    engine_report_text = compute_engine_report(st.session_state.profile, future_years)
    engine_msg = HumanMessage(content=engine_report_text)

    # create a temporary list for the LLM call (so engine report doesn't appear in chat history)
    convo_for_model = [st.session_state.messages[0]]  # system message
    convo_for_model.append(engine_msg)
    convo_for_model.extend(st.session_state.messages[1:])  # rest of conversation

    with st.chat_message("assistant"):
        with st.spinner("Connecting to your future self..."):
            response = llm.invoke(convo_for_model)
            st.markdown(response.content)

    st.session_state.messages.append(AIMessage(content=response.content))
