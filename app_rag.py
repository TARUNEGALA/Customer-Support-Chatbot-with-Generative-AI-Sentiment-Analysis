# app.py
import gradio as gr
from transformers import pipeline
from integrate import retrieve_top_k
from rag_utils import generate_answer

# Sentiment model
sentiment_model = pipeline("sentiment-analysis")

def chatbot(user_input):
    # Step 1: Sentiment analysis
    sentiment = sentiment_model(user_input)[0]

    # Step 2: Retrieve relevant answers from FAQs
    retrieved_docs = retrieve_top_k(user_input, top_k=3)
    context = " ".join(retrieved_docs)

    # Step 3: Generate final answer using RAG
    rag_response = generate_answer(user_input, context)

    # Step 4: Format reply with sentiment
    reply = f"Sentiment: {sentiment['label']} | Bot: {rag_response}"
    return reply

# Gradio UI
demo = gr.Interface(
    fn=chatbot,
    inputs="text",
    outputs="text",
    title="Customer Support Chatbot with RAG"
)

if __name__ == "__main__":
    demo.launch(share=True)
