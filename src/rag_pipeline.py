

from langchain_core.runnables import RunnableLambda

from src.config import get_retriever

from src.chains import (
    intent_chain,
    contextualize_chain,
    document_answer_chain,
    database_answer_chain,
    hybrid_answer_chain,
    history_answer_chain,
    general_chain
)

from src.query_router import retrieve_database


UNKNOWN_DOCUMENT = (
    "I don't know based on the provided document."
)


# ==========================================
# 1. DOCUMENT RETRIEVAL
# ==========================================

def retrieve_documents(question, role):

    retriever = get_retriever(role)

    documents = retriever.invoke(question)

    documents = [
        doc for doc in documents
        if doc.metadata.get("role") == role
    ]

    if not documents:
        return ""

    return "\n\n".join(
        doc.page_content for doc in documents
    )


# ==========================================
# 2. ROLE-AWARE PERSONAL ID QUESTION
# ==========================================

def correct_personal_id_question(
    original_question,
    rewritten_question,
    role
):

    q = original_question.lower().strip()

    generic_id_questions = [
        "what is my id",
        "what's my id",
        "give me my id",
        "tell me my id",
        "my id"
    ]

    # Do not override an explicitly requested ID type.
    explicit_id_types = [
        "student id",
        "trainer id",
        "mentor id",
        "admin id"
    ]

    asks_generic_id = any(
        phrase in q
        for phrase in generic_id_questions
    )

    asks_specific_id = any(
        phrase in q
        for phrase in explicit_id_types
    )

    if asks_generic_id and not asks_specific_id:

        role_id_questions = {
            "Student": "What is my student ID?",
            "Trainer": "What is my trainer ID?",
            "Mentor": "What is my mentor ID?",
            "Admin": "Show my admin profile."
        }

        return role_id_questions.get(
            role,
            rewritten_question
        )

    return rewritten_question


# ==========================================
# 3. DETECT DATABASE QUESTIONS
# ==========================================

def detect_database_question(question):

    q = question.lower()

    database_keywords = [

        # Counts
        "how many",
        "number of",
        "total number",
        "count",

        # Enrollment and assignments
        "enrolled",
        "enrollment",
        "assigned students",
        "assigned batch",

        # IDs
        "my id",
        "student id",
        "trainer id",
        "mentor id",

        # Personal information
        "my name",
        "my email",
        "my profile",
        "my details",
        "my information",
        "who am i",

        # Course
        "course name",
        "course id",
        "my course",
        "course difficulty",

        # Performance
        "readiness score",
        "assessment score",
        "student details",
        "student progress",
        "my assessment",
        "my performance",
        "my readiness",

        # Risk
        "risk student",
        "at risk",
        "at-risk",

        # Other personal fields
        "my expertise",
        "my experience",
        "my batch",
        "my trainer",
        "my mentor"
    ]

    return any(
        word in q for word in database_keywords
    )


# ==========================================
# 4. DETECT DOCUMENT QUESTIONS
# ==========================================

def detect_document_question(question):

    q = question.lower()

    document_keywords = [
        "policy",
        "policies",
        "responsibilities",
        "responsibility",
        "guidelines",
        "rules",
        "procedure",
        "procedures",
        "duties",
        "attendance policy",
        "mentor role",
        "trainer role"
    ]

    return any(
        word in q for word in document_keywords
    )


# ==========================================
# 5. DETECT HYBRID QUESTIONS
# ==========================================

def detect_hybrid_question(question):

    document_found = detect_document_question(
        question
    )

    database_found = detect_database_question(
        question
    )

    return document_found and database_found


# ==========================================
# 6. ROUTE REQUEST
# ==========================================

def route_request(inputs):

    question = inputs["input"]

    history = inputs.get(
        "chat_history", []
    )

    role = inputs["role"]

    user_id = inputs["user_id"]

    history_text = str(history)


    # --------------------------------------
    # STEP 1: LLM INTENT CLASSIFICATION
    # --------------------------------------

    intent = intent_chain.invoke({

        "input": question,

        "chat_history": history_text

    }).strip().upper()


    # --------------------------------------
    # STEP 2: DETERMINISTIC CLASSIFICATION
    # --------------------------------------

    if detect_hybrid_question(question):

        intent = "HYBRID"

    elif detect_document_question(question):

        intent = "DOCUMENT"

    elif detect_database_question(question):

        intent = "DATABASE"


    # --------------------------------------
    # STEP 3: REWRITE QUESTION
    # --------------------------------------

    standalone_question = contextualize_chain.invoke({

        "input": question,

        "chat_history": history_text

    })


    # --------------------------------------
    # STEP 4: CORRECT ROLE-SPECIFIC ID
    # --------------------------------------

    standalone_question = correct_personal_id_question(
        question,
        standalone_question,
        role
    )


    # --------------------------------------
    # STEP 5: CHECK REWRITTEN QUESTION
    # --------------------------------------

    if detect_hybrid_question(standalone_question):

        intent = "HYBRID"

    elif detect_document_question(standalone_question):

        intent = "DOCUMENT"

    elif detect_database_question(standalone_question):

        intent = "DATABASE"


    print("Detected intent:", intent)

    print("User role:", role)

    print("Rewritten question:", standalone_question)


    # ======================================
    # DOCUMENT RAG
    # ======================================

    if intent == "DOCUMENT":

        context = retrieve_documents(
            standalone_question,
            role
        )

        if not context:

            return UNKNOWN_DOCUMENT

        return document_answer_chain.invoke({

            "input": standalone_question,

            "context": context,

            "role": role

        })


    # ======================================
    # DATABASE RAG
    # ======================================

    elif intent == "DATABASE":

        database_context = retrieve_database(
            standalone_question,
            role,
            user_id
        )

        return database_answer_chain.invoke({

            "input": standalone_question,

            "context": database_context,

            "role": role

        })


    # ======================================
    # HYBRID RAG
    # ======================================

    elif intent == "HYBRID":

        document_context = retrieve_documents(
            standalone_question,
            role
        )

        database_context = retrieve_database(
            standalone_question,
            role,
            user_id
        )

        return hybrid_answer_chain.invoke({

            "input": standalone_question,

            "document_context": (
                document_context
                or "No relevant document information found."
            ),

            "database_context": database_context,

            "role": role

        })


    # ======================================
    # CONVERSATION HISTORY
    # ======================================

    elif intent == "HISTORY":

        return history_answer_chain.invoke({

            "input": question,

            "chat_history": history_text

        })


    # ======================================
    # GENERAL CONVERSATION
    # ======================================

    elif intent == "GENERAL":

        return general_chain.invoke({

            "input": question

        })


    return UNKNOWN_DOCUMENT


rag_chain = RunnableLambda(route_request)
