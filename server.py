from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from model import load_model, generate_answer
from retrieval import retrieve_data
from context_builder import build_conclusion_messages, build_messages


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
    conclusions = []

    for symbol in request.symbols:
        retrieved_data = retrieve_data(symbol)
        conclusion_messages = build_conclusion_messages(retrieved_data)
        # print(f"SYMBOL {symbol} CONCLUSION PROMPT:\n{conclusion_messages}")
        conclusion = generate_answer(conclusion_messages)
        conclusions.append(conclusion)
        # print(f"SYMBOL {symbol} CONCLUSION:\n{conclusion}")

    final_messages = build_messages(
        request.question,
        conclusions
    )
    # print(f"FINAL PROMPT:\n{final_messages}")
    answer = generate_answer(final_messages)
    # print(f"FINAL ANSWER:\n{answer}")

    return {
        "question": request.question,
        "symbols": request.symbols,
        "answer": answer
    }