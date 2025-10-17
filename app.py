import os
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.chat_models import ChatOpenAI

# Set your OpenAI API key here
os.environ["OPENAI_API_KEY"] = "your-openai-api-key"

def load_pdf(pdf_path):
    """Load and parse PDF pages."""
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    return pages

def split_into_chunks(pages):
    """Split PDF content into manageable text chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    chunks = splitter.split_documents(pages)
    return chunks

def create_vector_store(chunks):
    """Generate embeddings and store them in a FAISS vector database."""
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore

def build_qa_chain(vectorstore):
    """Build the retrieval-based question answering chain."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    qa_chain = RetrievalQA.from_chain_type(
        llm=ChatOpenAI(model_name="gpt-3.5-turbo"),
        retriever=retriever,
        return_source_documents=True
    )
    return qa_chain

def run_study_mate(pdf_path):
    print("📘 Loading PDF...")
    pages = load_pdf(pdf_path)

    print("🔍 Splitting content into chunks...")
    chunks = split_into_chunks(pages)

    print("🧠 Creating vector index...")
    vectorstore = create_vector_store(chunks)

    print("🤖 Initializing Q&A system...")
    qa = build_qa_chain(vectorstore)

    print("\n✅ Ready! Ask any question about the PDF below:\n")
    while True:
        user_query = input("❓ Your question (or type 'exit'): ")
        if user_query.lower() == "exit":
            break

        result = qa(user_query)
        answer = result['result']
        print("\n🧾 Answer:", answer)

        # Optional: show sources
        print("\n📚 Sources:")
        for doc in result['source_documents']:
            print(f"  - Page: {doc.metadata.get('page', 'Unknown')} | {doc.page_content[:100]}...")

if __name__ == "__main__":
    pdf_path = "your_pdf_file.pdf"  # 🔁 Replace with your own file path
    run_study_mate(pdf_path)
