# 🩺 Diabetes Medication Interaction Checker

A CrewAI-powered Streamlit app that checks if diabetes medications interact safely with OTC drugs, providing plain-language risk briefs.

## How it works
- Input your diabetes medications and the OTC drug you're asking about.
- A CrewAI agent uses web search and two custom safety-lookup tools to research the combination.
- Output: Risk Level, Plain-English Explanation, Mechanism, Action Steps, and When to Escalate.

## Tech Stack
CrewAI · Groq (gpt-oss-120b) · Serper · Streamlit

## Local Setup
1. `pip install -r requirements.txt`
2. Add `.streamlit/secrets.toml` with `GROQ_API_KEY` and `SERPER_API_KEY`.
3. `streamlit run app.py`

## Live Demo
[Deployed on Streamlit Cloud](your-app-url-here)
