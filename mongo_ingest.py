from dotenv import load_dotenv
load_dotenv()

import os
import certifi

from pymongo import MongoClient
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

MONGO_URI = os.getenv("MONGO_URI")

client = MongoClient(
    MONGO_URI,
    tlsCAFile=certifi.where()
)

mongo_db = client["test"]

companies = mongo_db["companies"]
jobs = mongo_db["jobs"]

documents = []
ids = []

for company in companies.find():

    company_jobs = jobs.find({
        "company": company["_id"]
    })

    for job in company_jobs:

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

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "jobId": str(job["_id"]),
                    "company": company.get("CompanyName")
                }
            )
        )

        ids.append(str(job["_id"]))

print("Total Documents:", len(documents))

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

vectorstore = Chroma.from_documents(
    documents=documents,
    ids=ids,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

print("Vector DB Created Successfully")