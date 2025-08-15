## Integrate the code with OpenAI APi
import os
from constants import openai_key
from langchain.llms import openai

import streamlit as st

os.environ["OPENAI_API_KEY"] = openai_key

## Streamlit Framework

st.title('Langchain Demo with OpenAI API')
input_text = st.text_input("Search the topic you want")

## OpenAI LLM Models
llm = openai(temperature = 0.8)


if input_text:
    st.write(llm(input_text))