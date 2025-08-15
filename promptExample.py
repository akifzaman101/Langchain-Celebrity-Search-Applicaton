## Integrate the code with OpenAI APi
import os
from constants import OpenAi_Key
from langchain.llms.openai import OpenAI
from langchain.prompts import PromptTemplate
from langchain.chains.llm import LLMChain
from langchain.chains.sequential import SequentialChain
from langchain.memory import ConversationBufferMemory
import streamlit as st

os.environ["OPENAI_API_KEY"] = OpenAi_Key

## Streamlit Framework
st.title('Celebriy Search results')
input_text = st.text_input("Search the topic you want")

## OpenAI LLM Models
llm = OpenAI(temperature = 0.8)

## Save nenories with ConversationBufferMemory
person_memory = ConversationBufferMemory(input_key='name', memory_key='chat_history')
dob_memory = ConversationBufferMemory(input_key='person', memory_key='chat_history')
descr_memory = ConversationBufferMemory(input_key='dob', memory_key='description_history')

## First Prompt Templates
first_input_propmt = PromptTemplate(
    input_variables = ['name'],
    template = "Tell me about celebrity {name}"
)

chain1 = LLMChain(llm = llm,prompt = first_input_propmt, verbose=True, output_key='person', memory=person_memory )


## Second Prompt Templates
second_input_prompt = PromptTemplate(
    input_variables = ['person'],
    template = "When was {person} born"
)

chain2 = LLMChain(llm = llm,prompt = second_input_prompt, verbose=True,output_key='dob', memory=dob_memory )


## Third Prompt Templates
third_input_prompt = PromptTemplate(
    input_variables = ['dob'],
    template = "Mention 5 major events happened around {dob} in the world"
)

chain3 = LLMChain(llm = llm,prompt = third_input_prompt, verbose=True,output_key='description', memory=descr_memory )


## Using SequentialChain to connect ll the chains
parent_chain = SequentialChain(chains=[chain1,chain2,chain3],input_variables=['name'],output_variables=['person','dob','description'],verbose=True)



if input_text:
    st.write(parent_chain({'name':input_text}))

    with st.expander('Person Name'):
        st.info(person_memory.buffer)

    with st.expander('Major Events'):
        st.info(descr_memory.buffer)