from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
from langchain_core.prompts import PromptTemplate
from langchain_chroma import Chroma

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

db = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

retriever = db.as_retriever(
    search_kwargs={"k": 2}
)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash"
)

chat_history = []

def format_history(history):
    return "\n".join(
        [
            f"User: {q}\nAssistant: {a}"
            for q, a in history
        ]
    )

prompt = PromptTemplate(
    template="""
You are a placement assistant.

Context:
{context}

Question:
{question}

Instructions:
- Answer only from the context.
- Include company name whenever mentioning a job.
- Include company name whenever mentioning a job.
- Include complete details if available.
- Do not omit important information.

Answer:
""",
    input_variables=["context", "question"]
)

chain = prompt | llm

while True:

    question = input(
        "\nAsk Question (type exit): "
    ).strip()

    if question.lower() == "exit":
        break

    if not question:
        continue

    docs = retriever.invoke(question)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    response = chain.invoke({
        "chat_history": format_history(chat_history),
        "context": context,
        "question": question
    })

    print("\nAnswer:")
    print(response.content)

    chat_history.append(
        (question, response.content)
    )