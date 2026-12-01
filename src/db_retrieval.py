
import json

from src.config import supabase_client


# ==========================================
# 1. GET LOGGED-IN USER PROFILE
# ==========================================

def get_profile(role, user_id):

    tables = {
        "Student": "students",
        "Mentor": "mentors",
        "Trainer": "trainers",
        "Admin": "learnai_users"
    }

    if role not in tables:
        raise ValueError("Invalid user role")

    table = tables[role]

    query = (
        supabase_client.table(table)
        .select("*")
        .eq("user_id", user_id)
        .limit(1)
    )

    if role == "Admin":
        query = query.eq("role", "Admin")

    result = query.execute()

    if not result.data:
        raise ValueError(
            f"{role} profile not found for this user"
        )

    return result.data[0]


# ==========================================
# 2. FETCH TABLE RECORDS
# ==========================================

def fetch_table(
    table,
    column=None,
    value=None,
    limit=20,
    columns="*"
):

    query = (
        supabase_client.table(table)
        .select(columns)
    )

    if column and value is not None:
        query = query.eq(column, value)

    result = query.limit(limit).execute()

    return result.data or []


# ==========================================
# 3. COUNT STUDENTS ASSIGNED TO MENTOR
# ==========================================

def get_mentor_student_count(mentor_id):

    result = (
        supabase_client.table("students")
        .select("student_id", count="exact")
        .eq("mentor_id", mentor_id)
        .limit(1)
        .execute()
    )

    return result.count or 0


# ==========================================
# 4. COUNT STUDENTS ASSIGNED TO TRAINER
# ==========================================

def get_trainer_student_count(trainer_id):

    result = (
        supabase_client.table("students")
        .select("student_id", count="exact")
        .eq("trainer_id", trainer_id)
        .limit(1)
        .execute()
    )

    return result.count or 0


# ==========================================
# 5. GET STUDENT ENROLLED COURSE
# ==========================================

def get_enrolled_course(profile):

    course_id = profile.get("course_id")

    if not course_id:
        return {
            "message": "No course is assigned to this student."
        }

    result = (
        supabase_client.table("courses")
        .select(
            "course_id, course_name, track, difficulty, duration_weeks"
        )
        .eq("course_id", course_id)
        .limit(1)
        .execute()
    )

    if not result.data:
        return {
            "course_id": course_id,
            "message": "Course details were not found."
        }

    return result.data[0]


# ==========================================
# 6. GET ALL ASSIGNED STUDENT IDs
# ==========================================

def get_assigned_student_ids(role, profile):

    if role == "Mentor":
        column = "mentor_id"
        value = profile.get("mentor_id")

    elif role == "Trainer":
        column = "trainer_id"
        value = profile.get("trainer_id")

    else:
        return []

    if not value:
        return []

    student_ids = []
    page_size = 500
    start = 0

    while True:

        result = (
            supabase_client.table("students")
            .select("student_id")
            .eq(column, value)
            .range(start, start + page_size - 1)
            .execute()
        )

        rows = result.data or []

        student_ids.extend([
            row["student_id"]
            for row in rows
            if row.get("student_id")
        ])

        if len(rows) < page_size:
            break

        start += page_size

    return student_ids


# ==========================================
# 7. FETCH RECORDS FOR ASSIGNED STUDENTS
# ==========================================

def fetch_assigned_student_records(
    table,
    student_ids,
    limit=30,
    columns="*"
):

    if not student_ids:
        return []

    records = []

    # Query IDs in smaller groups
    for start in range(0, len(student_ids), 100):

        id_group = student_ids[start:start + 100]

        result = (
            supabase_client.table(table)
            .select(columns)
            .in_("student_id", id_group)
            .limit(limit - len(records))
            .execute()
        )

        records.extend(result.data or [])

        if len(records) >= limit:
            break

    return records


# ==========================================
# 8. GET AT-RISK STUDENTS
# ==========================================

def get_risk_students(role, profile):

    student_ids = get_assigned_student_ids(
        role,
        profile
    )

    if not student_ids:
        return []

    # Get only the basic student information
    students = fetch_assigned_student_records(
        "students",
        student_ids,
        limit=100,
        columns="student_id, full_name"
    )

    student_names = {
        row["student_id"]: row.get("full_name")
        for row in students
    }

    risk_records = []

    # Retrieve only students marked as at risk
    for start in range(0, len(student_ids), 100):

        id_group = student_ids[start:start + 100]

        result = (
            supabase_client.table("student_features")
            .select(
                "student_id, readiness_score, readiness_band, at_risk_flag"
            )
            .in_("student_id", id_group)
            .eq("at_risk_flag", 1)
            .limit(30 - len(risk_records))
            .execute()
        )

        for row in result.data or []:

            student_id = row.get("student_id")

            risk_records.append({
                "student_id": student_id,
                "student_name": student_names.get(
                    student_id,
                    "Name not available"
                ),
                "readiness_score": row.get("readiness_score"),
                "readiness_band": row.get("readiness_band"),
                "at_risk_flag": row.get("at_risk_flag")
            })

        if len(risk_records) >= 30:
            break

    return risk_records


# ==========================================
# 9. MAIN DATABASE RETRIEVAL
# ==========================================

def get_database_context(question, role, user_id):

    # Get logged-in user's profile
    profile = get_profile(role, user_id)

    q = question.lower().strip()

    # Always include the complete logged-in user's profile
    records = {
        "my_profile": profile
    }

    # ======================================
    # STUDENT
    # ======================================

    if role == "Student":

        student_id = profile.get("student_id")

        # Course information
        if any(word in q for word in [
            "course",
            "enrolled",
            "enrollment",
            "difficulty",
            "duration",
            "track"
        ]):

            records["enrolled_course"] = (
                get_enrolled_course(profile)
            )

        # Student-related tables
        student_tables = {

            "student_features": [
                "readiness",
                "progress",
                "attendance",
                "study hours",
                "engagement",
                "risk",
                "performance",
                "learning"
            ],

            "skill_assessments": [
                "skill",
                "weakness",
                "strength",
                "assessment",
                "score"
            ],

            "practice_sessions": [
                "practice",
                "questions",
                "accuracy"
            ],

            "doubts": [
                "doubt",
                "resolved",
                "asked"
            ],

            "mock_interviews": [
                "interview",
                "communication",
                "technical score"
            ],

            "submissions": [
                "submission",
                "submitted",
                "assignment"
            ]
        }

        for table, keywords in student_tables.items():

            if any(word in q for word in keywords):

                records[table] = fetch_table(
                    table,
                    "student_id",
                    student_id,
                    limit=20
                )

    # ======================================
    # MENTOR
    # ======================================

    elif role == "Mentor":

        mentor_id = profile.get("mentor_id")

        student_ids = get_assigned_student_ids(
            role,
            profile
        )

        # Count assigned students
        if any(word in q for word in [
            "how many",
            "number of",
            "total",
            "count",
            "enrolled",
            "assigned"
        ]) and "student" in q:

            records["total_assigned_students"] = (
                get_mentor_student_count(mentor_id)
            )

        # At-risk students
        is_risk_question = any(word in q for word in [
            "risk student",
            "risk students",
            "at risk",
            "at-risk",
            "risk learners"
        ])

        if is_risk_question:

            records["risk_students"] = get_risk_students(
                "Mentor",
                profile
            )

        # Assigned student details
        elif any(word in q for word in [
            "student",
            "mentee",
            "assigned",
            "performance",
            "progress"
        ]):

            records["assigned_students"] = (
                fetch_assigned_student_records(
                    "students",
                    student_ids,
                    limit=30,
                    columns=(
                        "student_id, full_name, email, "
                        "course_id, batch_id, trainer_id, mentor_id"
                    )
                )
            )

        # Mentor escalations
        if any(word in q for word in [
            "escalation",
            "request",
            "pending"
        ]):

            records["mentor_escalations"] = fetch_table(
                "mentor_escalations",
                "mentor_id",
                mentor_id,
                limit=20
            )

        # Student readiness and assessments
        if any(word in q for word in [
            "skill",
            "readiness",
            "assessment",
            "score"
        ]):

            records["student_features"] = (
                fetch_assigned_student_records(
                    "student_features",
                    student_ids,
                    limit=30
                )
            )

        # Student doubts
        if "doubt" in q:

            records["doubts"] = (
                fetch_assigned_student_records(
                    "doubts",
                    student_ids,
                    limit=20
                )
            )

        # Student practice
        if "practice" in q:

            records["practice_sessions"] = (
                fetch_assigned_student_records(
                    "practice_sessions",
                    student_ids,
                    limit=20
                )
            )

        # Student interviews
        if "interview" in q:

            records["mock_interviews"] = (
                fetch_assigned_student_records(
                    "mock_interviews",
                    student_ids,
                    limit=20
                )
            )

    # ======================================
    # TRAINER
    # ======================================

    elif role == "Trainer":

        trainer_id = profile.get("trainer_id")

        student_ids = get_assigned_student_ids(
            role,
            profile
        )

        # Count assigned students
        if any(word in q for word in [
            "how many",
            "number of",
            "total",
            "count",
            "enrolled",
            "assigned"
        ]) and "student" in q:

            records["total_assigned_students"] = (
                get_trainer_student_count(trainer_id)
            )

        # At-risk students
        is_risk_question = any(word in q for word in [
            "risk student",
            "risk students",
            "at risk",
            "at-risk",
            "risk learners"
        ])

        if is_risk_question:

            records["risk_students"] = get_risk_students(
                "Trainer",
                profile
            )

        # Assigned students
        elif any(word in q for word in [
            "student",
            "assigned",
            "batch",
            "performance",
            "progress"
        ]):

            records["assigned_students"] = (
                fetch_assigned_student_records(
                    "students",
                    student_ids,
                    limit=30,
                    columns=(
                        "student_id, full_name, email, "
                        "course_id, batch_id, trainer_id, mentor_id"
                    )
                )
            )

        # Assigned courses
        if "course" in q:

            course_ids = list(set(
                row["course_id"]
                for row in fetch_assigned_student_records(
                    "students",
                    student_ids,
                    limit=100,
                    columns="student_id, course_id"
                )
                if row.get("course_id")
            ))

            if course_ids:

                course_records = []

                for start in range(0, len(course_ids), 100):

                    id_group = course_ids[start:start + 100]

                    result = (
                        supabase_client.table("courses")
                        .select(
                            "course_id, course_name, track, "
                            "difficulty, duration_weeks"
                        )
                        .in_("course_id", id_group)
                        .limit(100)
                        .execute()
                    )

                    course_records.extend(result.data or [])

                records["courses"] = course_records

        # Student performance
        if any(word in q for word in [
            "skill",
            "assessment",
            "score",
            "practice",
            "readiness",
            "progress"
        ]):

            records["student_features"] = (
                fetch_assigned_student_records(
                    "student_features",
                    student_ids,
                    limit=30
                )
            )

    # ======================================
    # ADMIN
    # ======================================

    elif role == "Admin":

        admin_tables = {

            "student": "students",
            "trainer": "trainers",
            "mentor": "mentors",
            "course": "courses",
            "assignment": "assignments",
            "assessment": "skill_assessments",
            "skill": "skill_assessments",
            "submission": "submissions",
            "practice": "practice_sessions",
            "doubt": "doubts",
            "interview": "mock_interviews",
            "escalation": "mentor_escalations",
            "progress": "student_features",
            "readiness": "student_features"
        }

        selected_tables = set()

        for keyword, table in admin_tables.items():

            if keyword in q:
                selected_tables.add(table)

        # Total student count
        if any(word in q for word in [
            "how many",
            "number of",
            "total",
            "count"
        ]) and "student" in q:

            result = (
                supabase_client.table("students")
                .select("student_id", count="exact")
                .limit(1)
                .execute()
            )

            records["total_student_records"] = (
                result.count or 0
            )

        # Retrieve requested tables
        for table in selected_tables:

            records[table] = fetch_table(
                table,
                limit=20
            )

    # ======================================
    # RETURN DATABASE CONTEXT
    # ======================================

    if not records:

        return "No matching database records found."

    return json.dumps(
        records,
        default=str,
        separators=(",", ":")
    )
