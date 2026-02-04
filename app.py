import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chat_models import init_chat_model
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_classic.chains.question_answering import load_qa_chain

from pinecone import Pinecone

load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")


st.set_page_config(page_title="PDF RAG Chatbot")
st.title("📄 PDF Question Answering Chatbot")

@st.cache_resource
def load_and_index_docs():
    loader = PyPDFDirectoryLoader("data/")
    documents = loader.load()

    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=50
    )
    docs = splitter.split_documents(documents)

    
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004"
    )

    
    pc = Pinecone(api_key=PINECONE_API_KEY)

    index = PineconeVectorStore.from_documents(
        docs,
        embeddings,
        index_name="chatbot",
        pinecone_api_key=PINECONE_API_KEY
    )

    return index

@st.cache_resource
def load_chain():
    model = init_chat_model("google_genai:gemini-2.5-flash")
    chain = load_qa_chain(model, chain_type="stuff")
    return chain

index = load_and_index_docs()
chain = load_chain()

def retrieve_answers(query):
    docs = index.similarity_search(query, k=2)
    response = chain.invoke({
        "input_documents": docs,
        "question": query
    })
    return response["output_text"]

query = st.text_input("Ask a question from the PDFs")

if query:
    with st.spinner("Thinking..."):
        answer = retrieve_answers(query)
        st.subheader("Answer")
        st.write(answer)
