from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
from src.graph import build_graph
from langchain_core.messages import HumanMessage
import uuid

router = APIRouter()
agent = build_graph()

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None 

class ChatResponse(BaseModel):
    response: str
    session_id: str

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        thread_id = request.session_id or str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}
        result = agent.invoke(
            {"messages": [HumanMessage(content=request.message)]}, 
            config=config
        )

        messages = result.get("messages", [])
        if not messages:
            return ChatResponse(response="Ошибка: бот не ответил", session_id=thread_id)
        last_message = messages[-1]
        
        return ChatResponse(response=last_message.content, session_id=thread_id)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))