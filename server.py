from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from model import load_model, generate_answer
from retrieval import retrieve_data
from context_builder import build_messages


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="Market Mind AI",
    lifespan=lifespan
)


class AskRequest(BaseModel):
    question: str
    symbols: list[str]


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": "finance-specialist-v7"
    }


@app.post("/ask")
def ask(request: AskRequest):

    retrieved_data = retrieve_data(request.symbols)

    messages = build_messages(
        request.question,
        retrieved_data
    )

    answer = generate_answer(messages)

    return {
        "question": request.question,
        "symbols": retrieved_data["symbols"],
        "answer": answer
    }