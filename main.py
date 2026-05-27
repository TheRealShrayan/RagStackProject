import os
import time
from dotenv import load_dotenv
from datasets import load_dataset
from langchain_core.documents import Document
from langchain_astradb import AstraDBVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


load_dotenv()


embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_store = AstraDBVectorStore(
    embedding=embeddings,
    collection_name="test",
    api_endpoint=os.getenv("ASTRA_DB_API_ENDPOINT"),
    token=os.getenv("ASTRA_DB_APPLICATION_TOKEN"),
)


philo_dataset = load_dataset("datastax/philosopher-quotes")["train"]
docs = []
for entry in philo_dataset:
    metadata = {"author": entry["author"]}
    if entry["tags"]:
        for tag in entry["tags"].split(";"):
            metadata[tag] = "y"
    docs.append(Document(page_content=entry["quote"], metadata=metadata))


batch_size = 5
for i in range(0, len(docs), batch_size):
    batch = docs[i : i + batch_size]
    try:
        vector_store.add_documents(batch)
        print(f"Inserted batch {i//batch_size + 1}")
    except Exception as e:
        print(f"Retrying batch {i//batch_size + 1} due to error: {e}")
        time.sleep(5)
        vector_store.add_documents(batch)


llm = ChatOpenAI(
    model="llama-3.3-70b-versatile",
    openai_api_base="https://api.groq.com/openai/v1",
    openai_api_key=os.getenv("GROQ_API_KEY"),
)

retriever = vector_store.as_retriever(search_kwargs={"k": 3})
prompt = ChatPromptTemplate.from_template("""
Answer the question based only on the supplied context. If you don't know the answer, say you don't know.
Context: {context}
Question: {question}
Your answer:
""")

chain = ({"context": retriever, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser())


result = chain.invoke("In the given context what subject are philosophers most concerned with?")
print(result)