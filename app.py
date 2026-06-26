from dotenv import load_dotenv
load_dotenv()

import os
import certifi

from fastapi import FastAPI
from pydantic import BaseModel

from pymongo import MongoClient
from bson import ObjectId

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)

from langchain_chroma import Chroma

app = FastAPI()
print("Placement RAG Service Started Successfully")
# ------------------------
# MongoDB
# ------------------------

MONGO_URI = os.getenv("MONGO_URI")

client = MongoClient(
    MONGO_URI,
    tlsCAFile=certifi.where()
)

mongo_db = client["test"]

companies = mongo_db["companies"]
jobs = mongo_db["jobs"]

# ------------------------
# Request Models
# ------------------------

class ChatRequest(BaseModel):
    question: str


class JobRequest(BaseModel):
    jobId: str

# ------------------------
# Embeddings + Chroma
# ------------------------

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

db = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

retriever = db.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 5,
        "fetch_k": 20
    }
)
# ------------------------
# LLM
# ------------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash"
)

prompt = PromptTemplate(
    template="""
You are an AI Placement Assistant.

Use ONLY the given context to answer.

Do NOT copy the context word by word.

Understand the information and answer naturally.

If multiple jobs exist, recommend the best ones.

If the answer is not available in the context, say:

"I couldn't find that information."

Context:

{context}

Question:

{question}

Helpful Answer:
""",
    input_variables=["context","question"]
)

chain = prompt | llm

# ------------------------
# Helper Function
# ------------------------

def create_document(company, job):

    text = f"""
Company Name: {company.get("CompanyName","")}

Industry:
{company.get("industry","")}

Description:
{company.get("description","")}

Job Title:
{job.get("title","")}

Skills:
{", ".join(job.get("skills", []))}

Minimum CGPA:
{job.get("eligibility", {}).get("minCGPA", "")}

Allowed Branches:
{", ".join(job.get("eligibility", {}).get("allowedBranches", []))}

Location:
{job.get("location", "")}

Salary:
{job.get("salary", "")}
"""

    return Document(
        page_content=text,
        metadata={
            "jobId": str(job["_id"]),
            "company": company.get("CompanyName")
        }
    )

# ------------------------
# Routes
# ------------------------

@app.get("/")
def home():
    return {
        "message": "Placement RAG API Running"
    }

# ------------------------
# Chat
# ------------------------

@app.post("/chat")
def chat(data: ChatRequest):

    docs = retriever.invoke(
        data.question
    )

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    response = chain.invoke({
        "context": context,
        "question": data.question
    })

    return {
        "answer": response.content
    }

# ------------------------
# Add Job
# ------------------------

@app.post("/add-job")
def add_job(data: JobRequest):

    job = jobs.find_one({
        "_id": ObjectId(data.jobId)
    })

    if not job:
        return {
            "success": False,
            "message": "Job not found"
        }

    company = companies.find_one({
        "_id": job["company"]
    })

    doc = create_document(
        company,
        job
    )

    db.add_documents(
        [doc],
        ids=[str(job["_id"])]
    )

    return {
        "success": True,
        "message": "Job added to vector DB"
    }

# ------------------------
# Update Job
# ------------------------

@app.put("/update-job")
def update_job(data: JobRequest):

    try:

        db.delete(
            ids=[data.jobId]
        )

        job = jobs.find_one({
            "_id": ObjectId(data.jobId)
        })

        if not job:
            return {
                "success": False,
                "message": "Job not found"
            }

        company = companies.find_one({
            "_id": job["company"]
        })

        doc = create_document(
            company,
            job
        )

        db.add_documents(
            [doc],
            ids=[str(job["_id"])]
        )

        return {
            "success": True,
            "message": "Vector updated"
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }

# ------------------------
# Delete Job
# ------------------------

@app.delete("/delete-job")
def delete_job(data: JobRequest):

    try:

        db.delete(
            ids=[data.jobId]
        )

        return {
            "success": True,
            "message": "Vector deleted"
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }
  