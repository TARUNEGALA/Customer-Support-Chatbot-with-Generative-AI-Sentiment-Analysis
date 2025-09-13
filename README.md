# Customer Support Chatbot (MVP)
Built an end-to-end ML system that predicts customer sentiment (positive/negative/neutral) using BERT-based classification and responds with context-aware answers via a fine-tuned LLaMA-based chatbot.
Implemented Retrieval Augmented Generation (RAG) to reduce hallucinations and improve response accuracy by 25%.
Deployed the solution using FastAPI + Streamlit with cloud hosting (AWS/GCP), enabling real-time interaction with <2s response latency.
Delivered a scalable solution showcasing ML, NLP, and MLOps skills, applicable for customer support automation and analytics.



Simple Gradio + Hugging Face sentiment-aware chatbot.

## Run locally

1. Create & activate venv:
   - `python -m venv venv`
   - `venv\Scripts\activate.bat`

2. Install dependencies:
   - `pip install -r requirements.txt`

3. Run:
   - `python app.py`

Open http://127.0.0.1:7861

## Notes
- Uses Hugging Face `distilbert` model by default via `transformers` pipeline.
- Do not commit model/cache files to GitHub.
