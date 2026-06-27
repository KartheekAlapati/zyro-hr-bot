import streamlit as st
import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. Setup Environment
os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 2. Load the index (Ensure 'zyro_faiss_index' folder is in the same repo)
vectorstore = FAISS.load_local("zyro_faiss_index", embeddings, allow_dangerous_deserialization=True)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 3. Setup LLM
llm = ChatGroq(model_name="llama-3.1-8b-instant", temperature=0)
prompt = ChatPromptTemplate.from_template("""You are an HR assistant. Answer using only this context: {context}. Question: {question}""")
chain = prompt | llm | StrOutputParser()

# 4. Streamlit UI
st.title("Zyro Dynamics HR Help Desk")
query = st.text_input("Ask an HR question:")
if query:
    docs = retriever.invoke(query)
    context = "\n".join([d.page_content for d in docs])
    answer = chain.invoke({"context": context, "question": query})
    st.write(answer)