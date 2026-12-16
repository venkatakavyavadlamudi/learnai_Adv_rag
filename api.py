
import os
import logging

from dotenv import load_dotenv
from fastapi import (
    FastAPI,
    HTTPException,
    Depends
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field

from src.config import supabase_client
from src.rag_pipeline import rag_chain


# ==================================================
# ENVIRONMENT CONFIGURATION
# ==================================================

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ==================================================
# FASTAPI APPLICATION
# ==================================================

app = FastAPI(
    title="LearnAI Advanced RAG API"
)


# Swagger will not display an authorization requirement.
# Backend authentication is still enforced manually.

security = HTTPBearer(
    auto_error=False,
    scheme_name="InternalBearer"
)


# ==================================================
# CORS CONFIGURATION
# ==================================================

frontend_origins = [
    origin.strip()
    for origin in os.getenv(
        "FRONTEND_ORIGINS",
        "http://localhost:5173"
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=frontend_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ==================================================
# REQUEST MODEL
# ==================================================

class ChatRequest(BaseModel):

    question: str = Field(min_length=1)

    chat_history: list = Field(
        default_factory=list
    )


# ==================================================
# SUPABASE AUTHENTICATION
# ==================================================

def get_authenticated_user(token):

    try:

        auth_response = supabase_client.auth.get_user(token)

        auth_user = auth_response.user

        if not auth_user:

            raise HTTPException(
                status_code=401,
                detail="Invalid or expired access token"
            )

        return str(auth_user.id)

    except HTTPException:
        raise

    except Exception:

        logger.warning(
            "Supabase authentication failed",
            exc_info=True
        )

        raise HTTPException(
            status_code=401,
            detail="Invalid or expired access token"
        )


# ==================================================
# AUTOMATIC ROLE DETECTION
# ==================================================

def get_user_role(user_id):

    role_tables = [
        ("Student", "students"),
        ("Mentor", "mentors"),
        ("Trainer", "trainers"),
        ("Admin", "learnai_users")
    ]

    matched_roles = []

    for role, table in role_tables:

        query = (
            supabase_client.table(table)
            .select("user_id")
            .eq("user_id", user_id)
            .limit(1)
        )

        if role == "Admin":

            query = query.eq(
                "role",
                "Admin"
            )

        result = query.execute()

        if result.data:

            matched_roles.append(role)

    if not matched_roles:

        raise HTTPException(
            status_code=403,
            detail="No LearnAI role profile found for this account"
        )

    if len(matched_roles) > 1:

        logger.error(
            "Multiple roles found for user %s: %s",
            user_id,
            matched_roles
        )

        raise HTTPException(
            status_code=403,
            detail="Multiple role profiles found. Contact the administrator."
        )

    return matched_roles[0]


# ==================================================
# RAG PROCESSING
# ==================================================

def process_chat(request, role, user_id):

    if not request.question.strip():

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    response = rag_chain.invoke({

        "input": request.question,

        "chat_history": request.chat_history,

        "role": role,

        "user_id": user_id

    })

    if isinstance(response, dict):

        answer = response.get(
            "answer",
            response.get("output", str(response))
        )

    else:

        answer = str(response)

    return answer


# ==================================================
# HOME ENDPOINT
# ==================================================

@app.get("/")
def home():

    return {

        "message": "LearnAI Advanced RAG API is running",

        "features": [

            "Document RAG",

            "Database Retrieval",

            "Hybrid RAG",

            "Conversation History",

            "General Conversation",

            "Supabase Authentication",

            "Automatic Role Detection"

        ]

    }


# ==================================================
# CHAT ENDPOINT
# SUPABASE AUTHENTICATION REQUIRED
# ==================================================

@app.post(
    "/chat",
    openapi_extra={"security": []}
)
def chat(

    request: ChatRequest,

    credentials: HTTPAuthorizationCredentials = Depends(security)

):

    try:

        # ------------------------------------------
        # 1. CHECK ACCESS TOKEN
        # ------------------------------------------

        if not credentials:

            raise HTTPException(
                status_code=401,
                detail="Supabase access token is required"
            )

        # ------------------------------------------
        # 2. VERIFY SUPABASE USER
        # ------------------------------------------

        user_id = get_authenticated_user(
            credentials.credentials
        )

        # ------------------------------------------
        # 3. AUTOMATICALLY DETECT USER ROLE
        # ------------------------------------------

        role = get_user_role(user_id)

        logger.info(
            "Authenticated user role: %s",
            role
        )

        # ------------------------------------------
        # 4. RUN ADVANCED RAG
        # ------------------------------------------

        answer = process_chat(
            request,
            role,
            user_id
        )

        # ------------------------------------------
        # 5. RETURN ANSWER
        # ------------------------------------------

        return {

            "answer": answer,

            "role": role

        }

    except HTTPException:

        raise

    except ValueError as error:

        logger.warning(
            "Profile or request error: %s",
            error
        )

        raise HTTPException(
            status_code=403,
            detail=str(error)
        )

    except Exception:

        logger.exception(
            "Advanced RAG failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to process your question"
        )
