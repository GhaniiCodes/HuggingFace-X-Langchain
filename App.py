import os
import streamlit as st
from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import HumanMessage

st.title("HuggingFace Chatbot")

load_dotenv(dotenv_path= r"D:\PYTHON\GENERATIVE AI\.ENV FILES\.env")
HuggingFace_API = os.getenv("HF_Token")
Model = "meta-llama/Meta-Llama-3.1-8B-Instruct"

llm = HuggingFaceEndpoint(
    repo_id=Model,
    huggingfacehub_api_token=HuggingFace_API,
    max_new_tokens=150,  # Control the maximum number of generated tokens
    temperature=0.7
)
Message = st.text_input("Enter a message")

if st.button("Get Response"):
    chat_model = ChatHuggingFace(llm=llm)
    messages = [HumanMessage(content=Message)]
    response = chat_model.invoke(messages)

    st.success(response.content)