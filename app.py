import streamlit as st
st.set_page_config(page_title="PromptCraft Catbot", page_icon="🤖", layout="centered")  # <-- move this here

from transformers import pipeline
from prompts import basic_prompt, role_based_prompt, reasoning_prompt

# Load the model (you can use 'distilgpt2' or 'gpt2-medium')
@st.cache_resource
def load_model():
    return pipeline("text-generation", model="distilgpt2")  # or "gpt2-medium"

generator = load_model()

st.title("PromptCraft Chatbot")
st.write("Compare how different prompt styles change responses, works completely!")

user_input = st.text_input("Enter your question or topic:")

if user_input:
    with st.spinner("Generating responses..."):
        prompts = {
            "Basic Prompt": basic_prompt(user_input),
            "Role-based Prompt": role_based_prompt(user_input),
            "Step-by-Step Reasoning Prompt": reasoning_prompt(user_input),
        }

        responses = {}
        for name, prompt in prompts.items():
            output = generator(prompt, max_length=120, num_return_sequences=1, do_sample=True)
            responses[name] = output[0]["generated_text"]

    # Display responses side by side
    st.subheader("Compare Responses")
    cols = st.columns(3)
    for (name, text), col in zip(responses.items(), cols):
        with col:
            st.markdown(f"### {name}")
            st.write(text)

st.markdown("---")
st.markdown("*This chatbot runs offline using Hugging Face GPT-2/DistilGPT-2 models.*")
