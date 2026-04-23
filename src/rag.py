import os
import re
from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from src.config import settings

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = BASE_DIR / settings.VECTOR_DB_PATH.lstrip("./")

def parse_country_name(text: str) -> str | None:
    match = re.search(r'Правила для локации:\s*([А-ЯA-Z][^\s(]+)', text, re.IGNORECASE)
    return match.group(1) if match else None

def get_category(file_name: str) -> str:
    name = file_name.lower()
    if "_rules" in name:
        prefix = name.split("_rules")[0]
        return prefix 
    else:
        return "general"

def load_documents():
    docs = []
    for file_path in DATA_DIR.glob("*.txt"):
        loader = TextLoader(file_path, encoding="utf-8")
        loaded = loader.load()
        category = get_category(file_path.name)
        for doc in loaded:
            doc.metadata["category"] = category
            if category != "general":
                country_name = parse_country_name(doc.page_content)
                doc.metadata["country_name"] = country_name or category.capitalize()
        docs.extend(loaded)
    return docs

def setup_vector_db():
    embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)
    if DB_PATH.exists():
        print(f"Загрузка существующей бд: {DB_PATH}")
        return Chroma(persist_directory=str(DB_PATH), embedding_function=embeddings)

    print("Индексация документов")
    documents = load_documents()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(DB_PATH)
    )
    print("бд создана и сохранена")
    return vector_db

def get_vector_store():
    embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)
    return Chroma(persist_directory=str(DB_PATH), embedding_function=embeddings)

def get_retriever():
    return get_vector_store.as_retriever(search_kwargs={"k": 8})

_known_countries = None
_country_name_to_category = None
_category_to_ru_name = None

def get_known_countries():
    global _known_countries
    if _known_countries is not None:
        return _known_countries
    store = get_vector_store()
    results = store.get(where={"category": {"$ne": "general"}})
    names = set()
    for meta in results.get("metadatas", []):
        if "country_name" in meta:
            names.add(meta["country_name"])
    _known_countries = list(names)
    return _known_countries

def get_country_name_to_category():
    global _country_name_to_category
    if _country_name_to_category is not None:
        return _country_name_to_category
    store = get_vector_store()
    results = store.get(where={"category": {"$ne": "general"}})
    mapping = {}
    for meta in results.get("metadatas", []):
        if "country_name" in meta and "category" in meta:
            mapping[meta["country_name"]] = meta["category"]
    _country_name_to_category = mapping
    return _country_name_to_category

def get_category_to_ru_name():
    global _category_to_ru_name
    if _category_to_ru_name is not None:
        return _category_to_ru_name
    from deep_translator import GoogleTranslator
    mapping = {}
    categories = set()
    store = get_vector_store()
    results = store.get(where={"category": {"$ne": "general"}})
    for meta in results.get("metadatas", []):
        if "category" in meta:
            categories.add(meta["category"])
    for cat in categories:
        try:
            ru_name = GoogleTranslator(source='en', target='ru').translate(cat)
            mapping[cat] = ru_name
        except:
            mapping[cat] = cat.capitalize()
    _category_to_ru_name = mapping
    return _category_to_ru_name