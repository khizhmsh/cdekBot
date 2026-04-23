from fastapi import FastAPI
from src.api import router
from src.rag import setup_vector_db
import os
import sys

os.environ['PYTHONIOENCODING'] = 'utf-8'
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

app = FastAPI(
    title="CdekStart RAG Agent",
    description="API для чат-бота по международной стажировке",
    version="1.0.0"
)

@app.on_event("startup")
async def startup():
    setup_vector_db()

app.include_router(router)