import gradio as gr
from transformers import pipeline

# Sentiment model
sentiment_model = pipeline("sentiment-analysis")

def chatbot(user_input):
    sentiment = sentiment_model(user_input)[0]
    if sentiment["label"] == "NEGATIVE":
        reply = "I’m sorry to hear that. Can you tell me more so I can help?"
    elif sentiment["label"] == "POSITIVE":
        reply = "Glad you’re happy! How else can I assist you?"
    else:
        reply = "Thanks for your feedback. How can I support you today?"
    return f"Sentiment: {sentiment['label']} | Bot: {reply}"

demo = gr.Interface(fn=chatbot, inputs="text", outputs="text", title="Customer Support Chatbot")
if __name__ == "__main__":
    demo.launch(share=True)