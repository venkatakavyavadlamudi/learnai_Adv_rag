# LearnAI – Advanced Role-Based RAG System

An AI-powered Role-Based Retrieval-Augmented Generation (RAG) system developed for **LearnAI – AI Student Learning & Career Success Platform**.

The system allows students, trainers, mentors and administrators to ask questions and receive context-aware responses using relevant LearnAI documents and database information.

## 1. Project Overview

LearnAI Advanced RAG provides an intelligent conversational assistant that retrieves relevant information before generating answers.

Instead of relying only on the language model's general knowledge, the system uses project-specific information to generate relevant responses.

### Key Features

- Role-based question answering.
- Document-based Retrieval-Augmented Generation.
- Database-based question answering.
- Hybrid retrieval using documents and database information.
- Conversation history handling.
- Contextual question rewriting.
- Role-specific document retrieval.
- FastAPI backend for frontend integration.
- Supabase vector storage.
- REST API deployment using Railway.

## 2. Supported User Roles

The RAG system supports four application roles:

| Role | Access |
|---|---|
| Student | Student policies and learning information |
| Trainer | Trainer policies and responsibilities |
| Mentor | Mentor policies and responsibilities |
| Admin | Administrative policies and information |

The system uses role-based retrieval to select relevant information for the selected user role.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Backend Framework | FastAPI |
| RAG Framework | LangChain |
| LLM Provider | Groq |
| Language Model | openai/gpt-oss-20b |
| Embedding Model | sentence-transformers/all-MiniLM-L6-v2 |
| Vector Database | Supabase |
| Vector Store Integration | LangChain SupabaseVectorStore |
| Document Loader | PyPDFLoader |
| Text Splitter | RecursiveCharacterTextSplitter |
| API Server | Uvicorn |
| Deployment | Railway |

## 4. System Architecture

```text
             LearnAI Application
                     |
                     |
                User Question
                     |
                     v
              FastAPI Backend
                  /chat
                     |
                     v
             RAG Pipeline
                     |
                     v
             Intent Detection
                     |
          +----------+----------+
          |          |          |
          v          v          v
       Document   Database   Hybrid
       Retrieval  Retrieval  Retrieval
          |          |          |
          v          v          v
       Supabase   Supabase   Combined
       Vector DB  Database   Context
          |          |          |
          +----------+----------+
                     |
                     v
             Context Preparation
                     |
                     v
                Groq LLM
                     |
                     v
             Generated Answer
                     |
                     v
              FastAPI Response
                     |
                     v
              LearnAI Frontend
```

## 5. RAG Workflow

### Step 1: Document Ingestion

The system loads role-specific PDF documents using PyPDFLoader.

The documents include:

- LearnAI_Student_Policy.pdf
- LearnAI_Trainer_Policy.pdf
- LearnAI_Mentor_Policy.pdf
- LearnAI_Admin_Policy.pdf

### Step 2: Text Chunking

The extracted document text is divided into smaller chunks using RecursiveCharacterTextSplitter.

Configuration:

- Chunk size: 500 characters
- Chunk overlap: 100 characters

Role and source filename metadata are attached to the document chunks.

### Step 3: Embedding Generation

The embedding model converts document chunks into numerical vector representations.

Model:

`sentence-transformers/all-MiniLM-L6-v2`

### Step 4: Vector Storage

The generated embeddings are stored in the Supabase vector database.

Configuration:

- Vector table: `data_storage`
- Matching function: `match_documents`

### Step 5: Question Processing

When a user submits a question:

1. The question is received by the backend.
2. The intent detection component identifies the question category.
3. Conversation history is considered when rewriting contextual questions.
4. The appropriate retrieval workflow is selected.
5. Relevant context is retrieved.
6. The LLM generates the response.

### Step 6: Answer Generation

Groq's `openai/gpt-oss-20b` model generates responses using the retrieved context and the appropriate answer chain.

## 6. Retrieval Configuration

The document retriever uses the following configuration:

| Parameter | Value |
|---|---|
| Retrieval method | Supabase vector similarity search |
| Top K | 3 |
| Role filtering | Enabled |
| Embeddings | all-MiniLM-L6-v2 |
| Vector table | data_storage |
| Query function | match_documents |

The retriever selects up to three relevant document chunks and filters them using the selected role.

## 7. Project Structure

```text
learnai_Adv_rag/
│
├── data/
│   ├── LearnAI_Student_Policy.pdf
│   ├── LearnAI_Trainer_Policy.pdf
│   ├── LearnAI_Mentor_Policy.pdf
│   └── LearnAI_Admin_Policy.pdf
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── chains.py
│   ├── query_router.py
│   └── rag_pipeline.py
│
├── api.py
├── main.py
├── ingest.py
├── requirements.txt
├── test_env.py
└── .gitignore
```

### Important Files

| File | Responsibility |
|---|---|
| `api.py` | FastAPI application and chat endpoint |
| `main.py` | Command-line chatbot interface |
| `ingest.py` | PDF loading, chunking and vector ingestion |
| `src/config.py` | LLM, embedding and Supabase configuration |
| `src/chains.py` | Intent detection and answer-generation chains |
| `src/query_router.py` | Database query routing |
| `src/rag_pipeline.py` | Main role-based RAG workflow |

## 8. Installation and Setup

### Prerequisites

- Python 3.10 or later
- Supabase account
- Groq API key
- Git

### Step 1: Clone the Repository

```bash
git clone https://github.com/venkatakavyavadlamudi/learnai_Adv_rag.git

cd learnai_Adv_rag
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

Windows:

```bash
venv\Scripts\activate
```

Linux/macOS:

```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_groq_api_key

SUPABASE_URL=your_supabase_project_url

SUPABASE_SERVICE_ROLE_KEY=your_supabase_service_role_key

FRONTEND_ORIGINS=http://localhost:5173
```

Replace the placeholder values with your actual credentials.

Never upload your `.env` file or expose your API keys publicly.

### Step 5: Configure Supabase

Configure the Supabase project with:

- A vector table named `data_storage`.
- The required embedding column and document metadata.
- A PostgreSQL matching function named `match_documents`.

The table and matching function must use the vector dimensions and schema expected by the embedding model and LangChain integration.

### Step 6: Ingest Documents

Run:

```bash
python ingest.py
```

This process:

1. Loads the role-specific PDF documents.
2. Extracts the text.
3. Splits the content into chunks.
4. Generates embeddings.
5. Stores the document chunks and metadata in Supabase.

## 9. Running the Application

### Run the FastAPI Backend

```bash
uvicorn api:app --reload
```

The local API will be available at:

`http://127.0.0.1:8000`

### API Documentation

Open:

`http://127.0.0.1:8000/docs`

### Health Check

Endpoint:

```http
GET /
```

Expected response:

```json
{
  "message": "LearnAI Role-Based RAG API is running"
}
```

## 10. API Documentation

### Chat Endpoint

**Method:** POST

**Endpoint:**

```http
/chat
```

### Request Body

The current FastAPI request model accepts:

```json
{
  "question": "What are the student responsibilities?",
  "role": "Student",
  "chat_history": []
}
```

### Response Structure

```json
{
  "answer": "Generated response based on the RAG workflow.",
  "role": "Student"
}
```

The answer content depends on the retrieved project information and the LLM response.

### Supported Roles

- Student
- Trainer
- Mentor
- Admin

## 11. Intent Detection and Query Routing

The RAG pipeline supports different question categories:

| Intent | Function |
|---|---|
| DOCUMENT | Retrieves relevant policy documents |
| DATABASE | Retrieves information from the application database |
| HYBRID | Combines document and database information |
| HISTORY | Uses previous conversation context |
| GENERAL | Handles general conversational questions |

This routing approach helps the application select an appropriate information source for different types of questions.

## 12. Deployment

The FastAPI backend is deployed using Railway.

**Deployment URL:**

https://learnaiadvrag-production.up.railway.app

**API Documentation:**

https://learnaiadvrag-production.up.railway.app/docs

The deployed service provides API access to the LearnAI application.

For Railway deployment, configure the required environment variables in the Railway project settings and use:

```bash
uvicorn api:app --host 0.0.0.0 --port $PORT
```

## 13. Future Improvements

- Return document source names and chunk metadata with every answer.
- Improve source attribution in the frontend.
- Strengthen no-answer detection.
- Add automated API tests.
- Improve retrieval accuracy.
- Add request validation and better error handling.
- Improve database query security and role authorization.

## 14. Project Links

**GitHub Repository:**

https://github.com/venkatakavyavadlamudi/learnai_Adv_rag

**Deployed Backend:**

https://learnaiadvrag-production.up.railway.app

**API Documentation:**

https://learnaiadvrag-production.up.railway.app/docs

**LearnAI Application:**

https://learnai-student-learning-career-success.ai.studio

---

**Developed as part of the LearnAI – AI Student Learning & Career Success Platform project.**
