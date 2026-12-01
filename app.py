import streamlit as st
import asyncio
import nest_asyncio
import os

# Apply nest_asyncio for CrewAI's async calls inside Streamlit
nest_asyncio.apply()

# --- Load Secrets (Streamlit Cloud will provide these) ---
os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
os.environ["SERPER_API_KEY"] = st.secrets["SERPER_API_KEY"]

from crewai import Agent, Task, Crew, LLM
from crewai_tools import SerperDevTool
from crewai.tools import tool

# --- Custom Tools ---
@tool("check_interaction_severity")
def check_interaction_severity(drug_pair: str) -> str:
    """Given a drug pair like 'metformin + ibuprofen', returns known interaction severity."""
    pair = drug_pair.lower().strip()
    known = {
        "metformin + ibuprofen": "CAUTION: NSAIDs may reduce kidney function; monitor renal status.",
        "metformin + naproxen": "CAUTION: NSAID — same kidney risk as ibuprofen.",
        "metformin + contrast dye": "AVOID: Risk of lactic acidosis; hold metformin before contrast.",
        "insulin + beta-blocker": "CAUTION: Beta-blockers can mask hypoglycemia symptoms.",
        "sglt2 inhibitor + diuretic": "CAUTION: Additive diuretic effect; monitor hydration.",
        "metformin + alcohol": "AVOID: Increased risk of lactic acidosis.",
        "insulin + corticosteroid": "CAUTION: Steroids raise blood glucose; adjust insulin.",
    }
    for key, verdict in known.items():
        if key in pair or pair in key:
            return verdict
    return "UNKNOWN: No built-in record. Recommend pharmacist consultation."

@tool("flag_otc_for_diabetes")
def flag_otc_for_diabetes(otc_name: str) -> str:
    """Checks whether an OTC drug is commonly risky for diabetes patients."""
    otc = otc_name.lower().strip()
    high_risk = ["pseudoephedrine", "phenylephrine", "prednisone", "corticosteroid", "dexamethasone"]
    caution = ["ibuprofen", "naproxen", "aspirin", "diclofenac"]
    safe = ["paracetamol", "acetaminophen", "loratadine", "cetirizine"]
    if any(k in otc for k in high_risk):
        return f"AVOID: {otc} can raise blood glucose or blood pressure significantly."
    if any(k in otc for k in caution):
        return f"CAUTION: {otc} may affect kidney function or interact with meds — short-term use."
    if any(k in otc for k in safe):
        return f"LOW RISK: {otc} is generally safe at standard doses."
    return f"UNKNOWN: No built-in flag for {otc}."

# --- CrewAI Setup ---
llm = LLM(model="groq/openai/gpt-oss-120b", temperature=0.2)

checker = Agent(
    role="Diabetes Medication Safety Checker",
    goal="Check diabetes medication interactions and OTC risks, return a plain-language verdict.",
    backstory="You are a clinical pharmacology assistant specialised in diabetes care.",
    tools=[SerperDevTool(), check_interaction_severity, flag_otc_for_diabetes],
    llm=llm,
    verbose=False,
    allow_delegation=False
)

task = Task(
    description=(
        "Patient's diabetes medications: {meds}. OTC drug asked about: {otc_query}.\n\n"
        "1) Call check_interaction_severity for each medication + the OTC drug.\n"
        "2) Call flag_otc_for_diabetes on the OTC drug.\n"
        "3) Use SerperDevTool ONCE to search '{meds} {otc_query} interaction diabetes'.\n"
        "4) Write a Markdown brief with: ## Risk Level, ## What This Means For You, "
        "## Why (Mechanism), ## What To Do, ## When To Escalate, ## Sources."
    ),
    expected_output="A Markdown brief.",
    agent=checker,
    markdown=True
)

crew = Crew(agents=[checker], tasks=[task], verbose=False)

# --- Streamlit UI ---
st.title("🩺 Diabetes Medication Interaction Checker")
st.write("Enter your diabetes medications and an OTC drug to check for safety.")

meds = st.text_input("Your diabetes medications (comma-separated)", "metformin, insulin")
otc = st.text_input("OTC drug you are asking about", "ibuprofen")

if st.button("Check Interaction"):
    if not meds.strip() or not otc.strip():
        st.warning("Please enter both medications and the OTC drug.")
    else:
        with st.spinner("Researching... This takes about 30-60 seconds."):
            try:
                result = asyncio.run(crew.kickoff_async(inputs={"meds": meds, "otc_query": otc}))
                st.markdown(result.raw)
            except Exception as e:
                st.error(f"Error: {e}")
                st.info("If this is a rate limit error, please wait a minute and try again.")
