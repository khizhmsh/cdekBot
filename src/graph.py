from typing import TypedDict, Annotated, List
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from src.config import settings
from src.rag import (
    get_vector_store, 
    get_known_countries, 
    get_country_name_to_category,
    get_category_to_ru_name
)
from deep_translator import GoogleTranslator
from functools import lru_cache
import os
import re

if not os.getenv("LLM_PROVIDER"):
    from dotenv import load_dotenv
    load_dotenv()

def get_llm():
    if settings.LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=settings.MODEL_NAME,
            api_key=settings.OPENAI_API_KEY,
            temperature=0.1,
            base_url=settings.OPENAI_BASE_URL
        )
    elif settings.LLM_PROVIDER == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=settings.MODEL_NAME, temperature=0.1)
    else:
        raise ValueError(f"Неизвестный LLM_PROVIDER: {settings.LLM_PROVIDER}")

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    context_docs: str
    needs_clarification: bool
    clarification_msg: str
    selected_country: str

@lru_cache(maxsize=20)
def translate_to_ru_en(word: str, target_lang: str) -> str:
    try:
        return GoogleTranslator(source='auto', target=target_lang).translate(word).lower()
    except:
        return word.lower()

def find_country_category(text: str) -> str:
    text_lower = text.lower()
    category_to_ru = get_category_to_ru_name()
    
    for category, ru_name in category_to_ru.items():
        ru_name_lower = ru_name.lower()
        if ru_name_lower in text_lower:
            return category
        try:
            translated_input = translate_to_ru_en(text_lower, 'en')
            if category.lower() in translated_input:
                return category
        except:
            pass
    return ""

def clarify(state: AgentState):
    store = get_vector_store()
    query = state["messages"][-1].content
    pre_docs = store.similarity_search(query, k=5)
    categories = {d.metadata.get("category", "general") for d in pre_docs}
    is_country_specific = categories != {"general"}

    selected_country = find_country_category(query)
    
    if not selected_country:
        for msg in reversed(state["messages"][:-1]):
            if msg.type == "human":
                selected_country = find_country_category(msg.content)
                if selected_country:
                    break

    if is_country_specific and not selected_country:
        known_countries = get_known_countries()
        countries_str = " или ".join(known_countries)
        return {
            "needs_clarification": True,
            "clarification_msg": f"Правила отличаются для разных стран ({countries_str}). Пожалуйста, уточните страну.",
            "selected_country": ""
        }

    return {
        "needs_clarification": False,
        "clarification_msg": "",
        "selected_country": selected_country
    }
    

def retrieve(state: AgentState):
    store = get_vector_store()
    query = state["messages"][-1].content
    country = state.get("selected_country", "")

    if country:
        country_docs = store.similarity_search(
            query, k=4, filter={"category": country}
        )
        general_docs = store.similarity_search(
            query, k=4, filter={"category": "general"}
        )
        docs = country_docs + general_docs
    else:
        docs = store.similarity_search(query, k=8)

    context = "\n---\n".join([d.page_content for d in docs])
    return {"context_docs": context}

def generate(state: AgentState):
    llm = get_llm()
    recent_history = state["messages"][-5:] if len(state["messages"]) > 5 else state["messages"]
    history_str = "\n".join([f"{m.type}: {m.content}" for m in recent_history])

    country = state.get("selected_country", "не указана")
    context = state["context_docs"]

    prompt = ChatPromptTemplate.from_messages([
        ("system", """Ты эксперт по программе международной стажировки "CdekStart".
Правила:
Отвечай только на основе предоставленного контекста. Ничего не выдумывай.
Если пользователь спрашивает про конкретную страну ({country}), используй только информацию с явным упоминанием этой страны и общую информацию (без указания страны).
Если контекст содержит данные по нескольким странам, игнорируй всё, кроме {country}.
Если в контексте нет точного ответа – скажи: "В доступных документах эта информация не указана."
Отвечай кратко, 1-2 предложения.
Сохраняй цифры и факты точно как в документах (стипендия, налог, тип визы).
В начале ответа указывай страну для которой был задан вопрос (если вопрос с ней связан)

Выбранная страна: {country}
Контекст из базы знаний: {context}
История диалога:
{history}"""),
        ("user", "Вопрос: {question}\n\nТвой ответ (строго по правилам):")
    ])

    chain = prompt | llm
    response = chain.invoke({
        "context": context,
        "history": history_str,
        "question": state["messages"][-1].content,
        "country": country
    })
    return {"messages": [AIMessage(content=response.content)]}

def ask_clarification(state: AgentState):
    return {"messages": [AIMessage(content=state["clarification_msg"])]}

def build_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("clarify", clarify)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("generate", generate)
    workflow.add_node("ask", ask_clarification)
    workflow.add_edge(START, "clarify")

    def route_after_clarify(state: AgentState):
        return "ask" if state["needs_clarification"] else "retrieve"

    workflow.add_conditional_edges("clarify", route_after_clarify, {
        "ask": "ask",
        "retrieve": "retrieve"
    })
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)
    workflow.add_edge("ask", END)

    checkpointer = MemorySaver()
    return workflow.compile(checkpointer=checkpointer)