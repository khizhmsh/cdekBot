# CdekStart RAG Agent

Контекстный RAG-агент на LangGraph для консультирования по правилам международной стажировки "CdekStart".

## Описание

Чат-бот, который отвечает на вопросы о программе стажировки на основе базы знаний. 

**Ключевые особенности:**
- Поддерживает контекст диалога (история сообщений в рамках сессии)
- Задаёт уточняющие вопросы, если запрос неоднозначен (например, не указана страна)
- Отвечает строго по документам - без галлюцинаций и выдумок
- Распознаёт названия стран на русском языке с учётом падежей (благодаря deep-translator)
- Поддерживает подключение к любой OpenAI-compatible LLM (Groq, OpenAI) или локальной Ollama

## Технологический стек

| Компонент | Технология |
|-----------|-----------|
| **Backend** | FastAPI, Python 3.10+ |
| **RAG Framework** | LangGraph, LangChain |
| **Vector Database** | ChromaDB |
| **Embeddings** | SentenceTransformers (`all-MiniLM-L6-v2`) |
| **LLM** | OpenAI-compatible API (Groq, OpenAI) или Ollama |
| **Translation** | deep-translator (распознавание стран на разных языках) |
| **Containerization** | Docker, Docker Compose |
| **API Docs** | Swagger UI (автоматически) |

## Структура проекта

```
.
├── data/                      # База знаний (5 текстовых файлов)
│   ├── general_info.txt       # Общая информация о программе
│   ├── deadlines.txt          # Сроки и дедлайны
│   ├── benefits.txt           # Льготы и преимущества
│   ├── germany_rules.txt      # Правила для Германии
│   └── france_rules.txt       # Правила для Франции
├── src/
│   ├── __init__.py
│   ├── api.py                 # FastAPI роуты (эндпоинт /chat)
│   ├── config.py              # Настройки приложения (pydantic-settings)
│   ├── graph.py               # LangGraph агент (узлы: clarify, retrieve, generate)
│   ├── main.py                # Точка входа FastAPI
│   └── rag.py                 # RAG компоненты (загрузка документов, векторная БД)
├── .env                       # Переменные окружения
├── .env.example               # Шаблон переменных окружения
├── .gitignore
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── README.md
```

### Предварительные требования

- **Docker и Docker Compose**
- **ИЛИ** Python 3.10+ и pip (для локального запуска)

---

### Вариант 1: Docker Compose

1. **Склонируйте репозиторий**
   ```bash
   git clone <your-repo-url>
   cd CDEKRAGAGENT
   ```

2. **Настройте переменные окружения**
   ```bash
   cp .env.example .env
   # Откройте .env в редакторе и добавьте ваш API ключ
   ```

3. **Запустите сервис**
   ```bash
   docker-compose up --build
   ```

4. **Проверьте работу**
   - 📚 Документация API: http://localhost:8000/docs
   - 🔌 API доступен на: http://localhost:8000

---

### Вариант 2: Локальный запуск (Python)

1. **Создайте виртуальное окружение**
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Linux/Mac
   # или
   .venv\Scripts\activate           # Windows
   ```

2. **Установите зависимости**
   ```bash
   pip install -r requirements.txt
   ```

3. **Настройте .env**
   ```bash
   cp .env.example .env
   # Отредактируйте .env, добавив API ключ
   ```

4. **Запустите приложение**
   ```bash
   uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
   ```

5. **Откройте** http://localhost:8000/docs

---

## Конфигурация

### Переменные окружения (.env)

| Переменная | Значение по умолчанию | Описание |
|------------|----------------------|----------|
| `LLM_PROVIDER` | `openai` | Провайдер LLM: `openai` или `ollama` |
| `OPENAI_API_KEY` | — | API ключ (обязательно для OpenAI/Groq) |
| `OPENAI_BASE_URL` | `https://api.groq.com/openai/v1` | Base URL для OpenAI-compatible API |
| `MODEL_NAME` | `llama-3.1-8b-instant` | Название модели LLM |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Модель для генерации эмбеддингов |
| `VECTOR_DB_PATH` | `./chroma_db` | Путь к директории векторной базы данных |

### Пример .env для Groq
```env
LLM_PROVIDER=openai
OPENAI_API_KEY=gsk_your_key_here
OPENAI_BASE_URL=https://api.groq.com/openai/v1
MODEL_NAME=llama-3.1-8b-instant
EMBEDDING_MODEL=all-MiniLM-L6-v2
VECTOR_DB_PATH=./chroma_db
```

### Пример .env для Ollama (локально)
```env
LLM_PROVIDER=ollama
MODEL_NAME=llama3.1
OPENAI_BASE_URL=http://localhost:11434/v1
EMBEDDING_MODEL=all-MiniLM-L6-v2
VECTOR_DB_PATH=./chroma_db
```
---

## API Reference

### POST /chat

Отправляет сообщение боту и получает ответ с поддержкой контекста.

**Endpoint:** `POST /chat`  
**Content-Type:** `application/json`

#### Request Body

```json
{
  "message": "Какая стипендия во Франции?",
  "session_id": "optional-uuid"
}
```

| Поле | Тип | Обязательное | Описание |
|------|-----|--------------|----------|
| `message` | string | Да | Текст вопроса пользователя |
| `session_id` | string | Нет | Уникальный идентификатор сессии для поддержания контекста. Если не указан - генерируется автоматически |

#### Response

```json
{
  "response": "Во Франции ставка стипендии составляет 1300 евро в месяц. Налог на стипендию: 20%.",
  "session_id": "unique-session-uuid"
}
```

| Поле | Тип | Описание |
|------|-----|----------|
| `response` | string | Ответ бота на основе базы знаний |
| `session_id` | string | Идентификатор сессии (используйте его для следующих запросов в том же диалоге) |

---

### Примеры запросов

#### cURL
```bash
# Простой запрос
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Какие дедлайны подачи документов?"}'

# Запрос с сессией
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Какая виза нужна?",
    "session_id": "my-session-123"
  }'
```

#### Python (requests)
```python
import requests

# Первый запрос
response = requests.post("http://localhost:8000/chat", json={
    "message": "Какая стипендия в Германии?"
})
data = response.json()
print(data["response"])
print(f"session_id: {data['session_id']}")

# Продолжение диалога с тем же session_id
response2 = requests.post("http://localhost:8000/chat", json={
    "message": "А какой налог?",
    "session_id": data["session_id"]
})
print(response2.json()["response"])
```

#### JavaScript (fetch)
```javascript
const response = await fetch('http://localhost:8000/chat', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    message: 'Какая стипендия во Франции?',
    session_id: 'user-123'
  })
});
const data = await response.json();
console.log(data.response);
```

---

### Этап 1: Индексация (при запуске)
- Текстовые файлы из `data/` загружаются и разбиваются на чанки (500 токенов)
- Для каждого чанка вычисляются эмбеддинги через `all-MiniLM-L6-v2`
- Данные сохраняются в ChromaDB с метаданными: `category` (france/germany/general)

### Этап 2: Обработка запроса
1. **clarify**: 
   - Определяет, относится ли вопрос к конкретной стране
   - Ищет название страны в запросе (поддержка падежей: "во франции", "германии" и т.д.)
   - Если страна не указана, но вопрос специфичен - возвращает запрос на уточнение

2. **retrieve**:
   - Выполняет семантический поиск в векторной БД
   - Если страна определена - фильтрует документы по `category`
   - Добавляет общие документы (без привязки к стране)

3. **generate**:
   - Формирует промпт с контекстом, историей диалога и инструкциями
   - Вызывает LLM для генерации ответа
   - Строго следует правилу: "ничего не выдумывать"

### Этап 3: Поддержка контекста
- `MemorySaver` от LangGraph сохраняет состояние диалога по `thread_id`
- История сообщений передаётся в промпт для генерации контекстных ответов

---
