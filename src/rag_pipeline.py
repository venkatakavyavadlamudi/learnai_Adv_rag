
import json
import re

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


# ==================================================
# 1. STANDARD RESPONSES
# ==================================================

UNKNOWN_DOCUMENT = (
    "I don't know based on the provided document."
)

UNKNOWN_DATABASE = (
    "I don't know based on the provided database records."
)

UNKNOWN_HISTORY = (
    "I don't have that information in our conversation."
)

UNKNOWN_HYBRID = (
    "I don't know based on the provided LearnAI information."
)

OUT_OF_SCOPE_RESPONSE = (
    "I can only answer questions using authorized LearnAI "
    "documents, Supabase records, and our conversation history."
)


VALID_ROLES = ["Student", "Trainer", "Mentor", "Admin"]


# ==================================================
# 2. FORMAT CONVERSATION HISTORY
# ==================================================

def format_history(history):

    if not history:
        return ""

    messages = []

    for message in history:

        role = ""
        content = ""

        # CLI history: ("human", question)
        #              ("assistant", answer)

        if isinstance(message, tuple) and len(message) == 2:

            role, content = message

        # API history: {"role": "user", "content": "..."}

        elif isinstance(message, dict):

            role = message.get("role", "user")
            content = message.get("content", "")

        # LangChain message objects

        elif hasattr(message, "content"):

            content = message.content

            class_name = message.__class__.__name__.lower()

            if "human" in class_name:

                role = "user"

            elif "ai" in class_name:

                role = "assistant"

        if not isinstance(content, str):
            continue

        if not content.strip():
            continue

        role = str(role).lower()

        if role in ["human", "user"]:

            messages.append(f"User: {content}")

        elif role in ["ai", "assistant"]:

            messages.append(f"Assistant: {content}")

    return "\n".join(messages)


# ==================================================
# 3. DOCUMENT RETRIEVAL
# ==================================================

def retrieve_documents(question, role):

    retriever = get_retriever(role)

    documents = retriever.invoke(question)

    # Enforce role-based filtering again.

    documents = [
        doc
        for doc in documents
        if doc.metadata.get("role") == role
    ]

    if not documents:

        return ""

    context = "\n\n".join(
        doc.page_content
        for doc in documents
        if doc.page_content.strip()
    )

    return context


# ==================================================
# 4. ROLE-AWARE PERSONAL ID QUESTION
# ==================================================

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


# ==================================================
# 5. DATABASE QUESTION DETECTION
# ==================================================

def detect_database_question(question):

    q = question.lower().strip()

    database_keywords = [

        # Counts and records

        "how many",
        "number of",
        "total number",
        "count",

        "enrolled",
        "enrollment",
        "assigned students",
        "assigned batch",

        # Personal profile

        "my id",
        "student id",
        "trainer id",
        "mentor id",
        "admin id",

        "my name",
        "my email",
        "my profile",
        "my details",
        "my information",
        "who am i",

        # Courses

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

        # Risk information

        "risk student",
        "risk students",
        "at risk",
        "at-risk",

        # Trainer / mentor information

        "my expertise",
        "my experience",
        "my batch",
        "my trainer",
        "my mentor",

        # Personal attendance

        "my attendance",
        "my attendance percentage",
        "my attendance record",
        "my current attendance"

    ]

    return any(
        keyword in q
        for keyword in database_keywords
    )


# ==================================================
# 6. DOCUMENT QUESTION DETECTION
# ==================================================

def detect_document_question(question):

    q = question.lower().strip()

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

        "trainer role",

        "admin role",

        "student role",

        "terms and conditions"

    ]

    return any(
        keyword in q
        for keyword in document_keywords
    )


# ==================================================
# 7. HYBRID QUESTION DETECTION
# ==================================================

def detect_hybrid_question(question):

    q = question.lower().strip()

    document_found = detect_document_question(q)

    # Require an explicit personal/database request.
    # A general policy question must not become HYBRID.

    database_phrases = [

        "my attendance",
        "my attendance percentage",
        "my attendance record",

        "my score",
        "my readiness score",
        "my assessment score",

        "my performance",
        "my progress",

        "my course",
        "my enrolled course",

        "my student id",
        "my trainer id",
        "my mentor id",

        "my profile",
        "my name",

        "my assessment"

    ]

    database_found = any(
        phrase in q
        for phrase in database_phrases
    )

    return document_found and database_found


# ==================================================
# 8. NAME STATEMENT DETECTION
# ==================================================

def extract_name_statement(question):

    match = re.match(
        r"^\s*my name is\s+([A-Za-z][A-Za-z .'-]{0,60})[.!]?\s*$",
        question,
        re.IGNORECASE
    )

    if match:

        return match.group(1).strip()

    return None


# ==================================================
# 9. NAME QUESTION DETECTION
# ==================================================

def is_name_question(question):

    q = question.lower().strip().rstrip("?.")

    phrases = [

        "what is my name",

        "what's my name",

        "tell me my name",

        "who am i"

    ]

    return q in phrases


# ==================================================
# 10. EXTRACT NAME FROM DATABASE PROFILE
# ==================================================

def extract_registered_name(database_context):

    try:

        if isinstance(database_context, str):

            if not database_context.strip():

                return None

            records = json.loads(database_context)

        elif isinstance(database_context, dict):

            records = database_context

        else:

            return None

        if not isinstance(records, dict):

            return None

        profile = records.get("my_profile", {})

        if not profile:

            profile = records.get("profile", {})

        if not isinstance(profile, dict):

            return None

        registered_name = (

            profile.get("full_name")

            or profile.get("name")

            or profile.get("student_name")

            or profile.get("trainer_name")

            or profile.get("mentor_name")

        )

        if registered_name:

            return str(registered_name).strip()

        return None

    except (ValueError, TypeError, AttributeError):

        return None


# ==================================================
# 11. ALLOWED SMALL TALK
# ==================================================

def is_allowed_small_talk(question):

    q = question.lower().strip().rstrip("!?.")

    allowed_phrases = [

        "hi",
        "hello",
        "hey",

        "good morning",
        "good afternoon",
        "good evening",

        "how are you",

        "thank you",
        "thanks",
        "thank you so much",

        "bye",
        "goodbye",

        "who are you",
        "what can you do"

    ]

    return q in allowed_phrases


# ==================================================
# 12. HISTORY QUESTION DETECTION
# ==================================================

def is_history_question(question):

    q = question.lower().strip()

    history_phrases = [

        "what did i say",

        "what did i ask",

        "what did you tell me",

        "what did we discuss",

        "what was my previous question",

        "what was my last question",

        "repeat your previous answer",

        "repeat your last answer",

        "what did i tell you",

        "what name did i tell you"

    ]

    return any(
        phrase in q
        for phrase in history_phrases
    )


# ==================================================
# 13. DETERMINE INTENT
# ==================================================

def determine_intent(question, history_text):

    # Priority 1: Small talk

    if is_allowed_small_talk(question):

        return "GENERAL"

    # Priority 2: Both document and database

    if detect_hybrid_question(question):

        return "HYBRID"

    # Priority 3: Document question

    if detect_document_question(question):

        return "DOCUMENT"

    # Priority 4: Database question

    if detect_database_question(question):

        return "DATABASE"

    # Priority 5: Conversation history

    if is_history_question(question):

        return "HISTORY"

    # All remaining questions are classified
    # using the intent model.

    try:

        detected = intent_chain.invoke({

            "input": question,

            "chat_history": history_text

        })

        detected = str(detected).strip().upper()

        # Accept only these supported categories.

        valid_intents = [

            "DOCUMENT",
            "DATABASE",
            "HYBRID",
            "HISTORY",
            "OUT_OF_SCOPE"

        ]

        # GENERAL is allowed only through the
        # explicit small-talk allowlist above.

        if detected == "GENERAL":

            return "OUT_OF_SCOPE"

        # Handle responses containing extra text.

        for intent in valid_intents:

            if detected == intent:

                return intent

        return "OUT_OF_SCOPE"

    except Exception as error:

        print("Intent detection error:", error)

        return "OUT_OF_SCOPE"


# ==================================================
# 14. MAIN ROUTING FUNCTION
# ==================================================

def route_request(inputs):

    question = inputs["input"].strip()

    history = inputs.get("chat_history", [])

    role = inputs["role"]

    user_id = inputs["user_id"]

    # Validate role.

    if role not in VALID_ROLES:

        return OUT_OF_SCOPE_RESPONSE

    history_text = format_history(history)

    # ==========================================
    # STEP 1: HANDLE NAME STATEMENT
    # ==========================================

    stated_name = extract_name_statement(question)

    if stated_name:

        print("Detected intent: GENERAL")

        print("User role:", role)

        return f"Nice to meet you, {stated_name}!"

    # ==========================================
    # STEP 2: DETERMINE INTENT
    # ==========================================

    intent = determine_intent(
        question,
        history_text
    )

    print("Detected intent:", intent)

    print("User role:", role)

    # ==========================================
    # STEP 3: REJECT OUT-OF-SCOPE QUESTIONS
    # ==========================================

    if intent == "OUT_OF_SCOPE":

        return OUT_OF_SCOPE_RESPONSE

    # ==========================================
    # STEP 4: REWRITE QUESTION
    # ==========================================

    try:

        standalone_question = contextualize_chain.invoke({

            "input": question,

            "chat_history": history_text

        }).strip()

        if not standalone_question:

            standalone_question = question

    except Exception:

        standalone_question = question

    # ==========================================
    # STEP 5: ROLE-SPECIFIC ID CORRECTION
    # ==========================================

    standalone_question = correct_personal_id_question(

        question,

        standalone_question,

        role

    )

    print("Rewritten question:", standalone_question)

    # IMPORTANT:
    # Never reclassify the rewritten question.
    # Keep the intent determined from the original.

    # ==========================================
    # STEP 6: DOCUMENT RAG
    # ==========================================

    if intent == "DOCUMENT":

        try:

            document_context = retrieve_documents(

                standalone_question,

                role

            )

            if not document_context:

                return UNKNOWN_DOCUMENT

            return document_answer_chain.invoke({

                "input": standalone_question,

                "context": document_context,

                "role": role

            })

        except Exception as error:

            print("Document retrieval error:", error)

            return UNKNOWN_DOCUMENT

    # ==========================================
    # STEP 7: DATABASE RAG
    # ==========================================

    elif intent == "DATABASE":

        try:

            database_context = retrieve_database(

                standalone_question,

                role,

                user_id

            )

            # Name questions must use the authenticated
            # user's actual database profile.

            if is_name_question(question):

                registered_name = extract_registered_name(
                    database_context
                )

                if registered_name:

                    return (
                        f"Your registered name is "
                        f"**{registered_name}**."
                    )

                return (
                    "I couldn't find your registered name "
                    "in your authenticated database profile."
                )

            if not database_context:

                return UNKNOWN_DATABASE

            return database_answer_chain.invoke({

                "input": standalone_question,

                "context": database_context,

                "role": role

            })

        except Exception as error:

            print("Database retrieval error:", error)

            return UNKNOWN_DATABASE

    # ==========================================
    # STEP 8: HYBRID RAG
    # ==========================================

    elif intent == "HYBRID":

        try:

            document_context = retrieve_documents(

                standalone_question,

                role

            )

            database_context = retrieve_database(

                standalone_question,

                role,

                user_id

            )

            if not document_context and not database_context:

                return UNKNOWN_HYBRID

            return hybrid_answer_chain.invoke({

                "input": standalone_question,

                "document_context": (

                    document_context

                    or "No relevant document information found."

                ),

                "database_context": (

                    database_context

                    or "No relevant database information found."

                ),

                "role": role

            })

        except Exception as error:

            print("Hybrid retrieval error:", error)

            return UNKNOWN_HYBRID

    # ==========================================
    # STEP 9: CONVERSATION HISTORY
    # ==========================================

    elif intent == "HISTORY":

        if not history_text:

            return UNKNOWN_HISTORY

        return history_answer_chain.invoke({

            "input": question,

            "chat_history": history_text

        })

    # ==========================================
    # STEP 10: ALLOWED SMALL TALK
    # ==========================================

    elif intent == "GENERAL":

        # Only explicitly allowed greetings and
        # acknowledgements reach this section.

        return general_chain.invoke({

            "input": question

        })

    # ==========================================
    # STEP 11: DEFAULT REJECTION
    # ==========================================

    return OUT_OF_SCOPE_RESPONSE


# ==================================================
# 15. CREATE RAG CHAIN
# ==================================================

rag_chain = RunnableLambda(route_request)
