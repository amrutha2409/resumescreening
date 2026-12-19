
import sys
import json
import csv
import io
import os
import re
import sqlite3
import secrets

from pathlib import Path

import joblib

from flask import (
    Flask,
    render_template,
    request,
    send_file,
    session,
    redirect,
    url_for,
    flash
)

from werkzeug.utils import secure_filename
from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from PyPDF2 import PdfReader
from docx import Document


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(BASE_DIR / "src"))

from preprocessing import preprocess_text


app = Flask(__name__)

app.secret_key = os.environ.get(
    "FLASK_SECRET_KEY",
    "local-development-key-change-before-deployment"
)

MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"
METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"

UPLOAD_FOLDER = BASE_DIR / "uploads"
DATABASE_PATH = BASE_DIR / "users.db"

UPLOAD_FOLDER.mkdir(exist_ok=True)

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {"pdf", "docx", "txt"}

# Screening results are stored per logged-in user
screening_results = {}


# ==========================================
# 2. LOAD EXISTING ML MODEL
# ==========================================

try:
    model = joblib.load(MODEL_PATH)
    print("ML model loaded successfully!")

except Exception as error:
    model = None
    print("Error loading ML model:", error)


# ==========================================
# 3. DATABASE INITIALIZATION
# ==========================================

def init_db():

    connection = sqlite3.connect(DATABASE_PATH)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)

    connection.commit()
    connection.close()


init_db()


# ==========================================
# 4. HELPER FUNCTIONS
# ==========================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


def get_screening_id():

    return str(session.get("user_id"))


# ==========================================
# 5. EXTRACT TEXT FROM FILES
# ==========================================

def extract_text(file):

    filename = secure_filename(file.filename)

    if "." not in filename:
        raise ValueError("Invalid file name.")

    extension = filename.rsplit(".", 1)[1].lower()

    text = ""

    try:

        if extension == "pdf":

            pdf = PdfReader(file)

            for page in pdf.pages:

                page_text = page.extract_text()

                if page_text:
                    text += page_text + "\n"

        elif extension == "docx":

            document = Document(file)

            for paragraph in document.paragraphs:

                text += paragraph.text + "\n"

        elif extension == "txt":

            text = file.read().decode(
                "utf-8",
                errors="ignore"
            )

    except Exception as error:

        raise ValueError(
            f"Could not read {filename}: {error}"
        )

    return text


# ==========================================
# 6. RESUME-ONLY VALIDATION
# ==========================================

def validate_resume(text):

    if not text or len(text.strip()) < 100:

        return False, (
            "Document is too short to be a valid resume."
        )

    text_lower = text.lower()

    # --------------------------------------
    # A. Detect project-report structure
    # --------------------------------------

    report_indicators = [

        "abstract",
        "table of contents",
        "literature review",
        "methodology",
        "proposed system",
        "existing system",
        "system architecture",
        "implementation",
        "conclusion",
        "references",
        "bibliography",
        "chapter 1",
        "chapter 2",
        "project report",
        "problem statement",
        "scope of the project",
        "software requirements",
        "hardware requirements"

    ]

    report_count = sum(
        1
        for keyword in report_indicators
        if keyword in text_lower
    )

    # Reject documents with several report sections.
    if report_count >= 3:

        return False, (
            "Project reports and academic documents are "
            "not accepted. Please upload a resume only."
        )

    # --------------------------------------
    # B. Check contact information
    # --------------------------------------

    email_pattern = (
        r"\b[A-Za-z0-9._%+-]+@"
        r"[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    )

    phone_pattern = (
        r"(?<!\d)(?:\+?\d{1,3}[-.\s]?)?"
        r"(?:\d[-.\s]?){9,12}(?!\d)"
    )

    has_email = bool(
        re.search(email_pattern, text)
    )

    has_phone = bool(
        re.search(phone_pattern, text)
    )

    if not has_email and not has_phone:

        return False, (
            "Resume contact information was not identified. "
            "Please include an email address or phone number."
        )

    # --------------------------------------
    # C. Check resume sections
    # --------------------------------------

    resume_sections = [

        "professional summary",
        "career objective",
        "profile summary",
        "work experience",
        "professional experience",
        "employment history",
        "technical skills",
        "skills",
        "education",
        "educational qualification",
        "academic qualification",
        "internship",
        "certification",
        "certifications",
        "projects",
        "achievements",
        "qualifications",
        "experience"

    ]

    section_count = sum(
        1
        for section in resume_sections
        if section in text_lower
    )

    if section_count < 2:

        return False, (
            "Resume sections were not identified properly. "
            "Please upload a valid resume containing "
            "education, skills, experience or similar sections."
        )

    # --------------------------------------
    # D. Check useful resume content
    # --------------------------------------

    content_indicators = [

        "python",
        "java",
        "javascript",
        "sql",
        "html",
        "css",
        "machine learning",
        "communication",
        "teamwork",
        "bachelor",
        "master",
        "degree",
        "university",
        "college",
        "developer",
        "engineer",
        "analyst",
        "manager",
        "intern"

    ]

    content_count = sum(
        1
        for keyword in content_indicators
        if keyword in text_lower
    )

    if content_count < 2:

        return False, (
            "Insufficient career-related information. "
            "Please upload a complete resume."
        )

    return True, "Valid resume."


# ==========================================
# 7. ML PREDICTION
# ==========================================

def predict_resume(text):

    if model is None:

        raise ValueError(
            "ML model is not loaded. "
            "Check models/best_model.pkl."
        )

    processed_text = preprocess_text(text)

    if not processed_text.strip():

        raise ValueError(
            "No usable text was found in this resume."
        )

    prediction = model.predict([processed_text])[0]

    confidence = 0.0
    scores = {}

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(
            [processed_text]
        )[0]

        classes = model.classes_

        scores = {

            str(category): round(
                float(probability) * 100,
                2
            )

            for category, probability in zip(
                classes,
                probabilities
            )

        }

        confidence = max(scores.values())

    return {

        "category": str(prediction),

        "confidence": round(
            float(confidence),
            2
        ),

        "scores": scores

    }


# ==========================================
# 7A. AUTOMATIC SKILLS EXTRACTION
# ==========================================

SKILL_KEYWORDS = [
    "python", "java", "javascript", "typescript", "c", "c++", "c#",
    "html", "css", "react", "angular", "node.js", "flask", "django",
    "sql", "mysql", "postgresql", "mongodb", "excel", "power bi",
    "tableau", "machine learning", "deep learning", "data analysis",
    "data science", "pandas", "numpy", "scikit-learn", "tensorflow",
    "pytorch", "git", "github", "docker", "aws", "azure",
    "communication", "teamwork", "problem solving", "leadership",
    "project management", "testing", "rest api"
]


def extract_skills(text):
    """Return skills found in resume text using whole-word matching."""
    text_lower = text.lower()
    found = []

    for skill in SKILL_KEYWORDS:
        pattern = r"(?<![a-z0-9])" + re.escape(skill.lower()) + r"(?![a-z0-9])"
        if re.search(pattern, text_lower):
            found.append(skill)

    return sorted(set(found))


def calculate_job_match(resume_skills, job_skills):
    """Calculate a transparent keyword overlap score."""
    required = set(job_skills)
    if not required:
        return 0.0, []

    matched = sorted(required.intersection(set(resume_skills)))
    score = round((len(matched) / len(required)) * 100, 2)
    return score, matched


# ==========================================
# 8. HOME PAGE
# ==========================================

@app.route("/")
def home():

    if "user_id" in session:

        return redirect(url_for("dashboard"))

    return render_template("index.html")


# ==========================================
# 9. USER REGISTRATION
# ==========================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = request.form.get(
            "name", ""
        ).strip()

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get(
            "password", ""
        )

        if not name or not email or len(password) < 8:

            flash(
                "Enter your name and email. "
                "Password must contain at least 8 characters."
            )

            return redirect(url_for("register"))

        connection = sqlite3.connect(DATABASE_PATH)

        try:

            connection.execute(
                """
                INSERT INTO users (name, email, password)
                VALUES (?, ?, ?)
                """,
                (
                    name,
                    email,
                    generate_password_hash(password)
                )
            )

            connection.commit()

            flash(
                "Account created successfully! Please login."
            )

            return redirect(url_for("login"))

        except sqlite3.IntegrityError:

            flash(
                "This email is already registered."
            )

            return redirect(url_for("register"))

        finally:

            connection.close()

    return render_template("register.html")


# ==========================================
# 10. USER LOGIN
# ==========================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get(
            "password", ""
        )

        connection = sqlite3.connect(DATABASE_PATH)

        connection.row_factory = sqlite3.Row

        try:

            user = connection.execute(
                """
                SELECT * FROM users
                WHERE email = ?
                """,
                (email,)
            ).fetchone()

        finally:

            connection.close()

        if user and check_password_hash(
            user["password"],
            password
        ):

            session.clear()

            session["user_id"] = user["id"]
            session["user_name"] = user["name"]

            flash("Login successful!")

            return redirect(url_for("dashboard"))

        flash("Invalid email or password.")

        return redirect(url_for("login"))

    return render_template("login.html")


# ==========================================
# 11. USER LOGOUT
# ==========================================

@app.route("/logout")
def logout():

    session.clear()

    flash("You have been logged out.")

    return redirect(url_for("login"))


# ==========================================
# 12. DASHBOARD
# ==========================================

@app.route("/dashboard")
def dashboard():

    if "user_id" not in session:

        return redirect(url_for("login"))

    metrics = {}

    if METRICS_PATH.exists():

        try:

            with open(
                METRICS_PATH,
                "r",
                encoding="utf-8"
            ) as file:

                metrics = json.load(file)

        except (json.JSONDecodeError, OSError) as error:

            print("Metrics loading error:", error)

    model_names = []
    accuracy_values = []

    if isinstance(metrics, dict):

        for model_name, values in metrics.items():

            if isinstance(values, dict):

                model_names.append(str(model_name))

                accuracy_values.append(
                    round(
                        float(values.get("accuracy", 0)) * 100,
                        2
                    )
                )

    current_results = screening_results.get(
        get_screening_id(),
        []
    )

    category_counts = {}

    for result in current_results:

        category = result["category"]

        category_counts[category] = (
            category_counts.get(category, 0) + 1
        )

    category_names = list(category_counts.keys())

    category_values = list(category_counts.values())

    best_model = "Not Available"

    if accuracy_values:

        best_index = accuracy_values.index(
            max(accuracy_values)
        )

        best_model = model_names[best_index]

    return render_template(
        "dashboard.html",
        metrics=metrics,
        model_names=model_names,
        accuracy_values=accuracy_values,
        category_names=category_names,
        category_values=category_values,
        best_model=best_model,
        total_resumes=len(current_results)
    )


# ==========================================
# 13. RESUME UPLOAD AND SCREENING
# ==========================================

@app.route("/upload", methods=["GET", "POST"])
def upload():

    if "user_id" not in session:

        return redirect(url_for("login"))

    results = []
    errors = []

    if request.method == "POST":

        files = request.files.getlist("resumes")

        if not files or all(
            not file.filename for file in files
        ):

            errors.append(
                "Please select at least one resume."
            )

        else:

            for file in files:

                if not file.filename:
                    continue

                filename = secure_filename(
                    file.filename
                )

                if not allowed_file(filename):

                    errors.append(
                        f"{filename}: Only PDF, DOCX and TXT "
                        "files are allowed."
                    )

                    continue

                try:

                    # Step 1: Extract document text
                    text = extract_text(file)

                    # Step 2: Validate that it is a resume
                    is_resume, message = validate_resume(text)

                    if not is_resume:

                        errors.append(
                            f"{filename}: {message}"
                        )

                        continue

                    # Step 3: Only valid resumes reach the ML model
                    prediction = predict_resume(text)

                    result = {

                        "filename": filename,

                        "category": prediction["category"],

                        "confidence": prediction["confidence"],

                        "scores": prediction["scores"],

                        "skills": extract_skills(text),

                        "match_score": None,

                        "matched_skills": []

                    }

                    results.append(result)

                    screening_id = get_screening_id()

                    if screening_id not in screening_results:

                        screening_results[screening_id] = []

                    screening_results[screening_id].append(
                        result
                    )

                except Exception as error:

                    errors.append(
                        f"{filename}: {str(error)}"
                    )

    return render_template(
        "upload.html",
        results=results,
        errors=errors
    )


# ==========================================
# 14. JOB DESCRIPTION MATCHING
# ==========================================

@app.route("/job-match", methods=["GET", "POST"])
def job_match():

    if "user_id" not in session:
        return redirect(url_for("login"))

    current_results = screening_results.get(
        get_screening_id(), []
    )

    errors = []
    job_description = ""

    if request.method == "POST":

        job_description = request.form.get(
            "job_description", ""
        ).strip()

        if len(job_description) < 20:

            errors.append(
                "Please enter a job description with at least 20 characters."
            )

        elif not current_results:

            errors.append(
                "Please upload and screen resumes before matching."
            )

        else:

            required_skills = extract_skills(job_description)

            if not required_skills:

                errors.append(
                    "No supported skills detected. Include skills "
                    "such as Python, SQL, HTML or Machine Learning."
                )

            else:

                for result in current_results:

                    score, matched = calculate_job_match(
                        result.get("skills", []),
                        required_skills
                    )

                    result["match_score"] = score
                    result["matched_skills"] = matched
                    result["required_skills"] = required_skills

                flash("Job matching completed successfully!")

    return render_template(
        "job_match.html",
        results=current_results,
        errors=errors,
        job_description=job_description,
        total_resumes=len(current_results)
    )

# ==========================================
# 15. RESUME RANKING
# ==========================================

@app.route("/ranking")
def ranking():

    if "user_id" not in session:
        return redirect(url_for("login"))

    current_results = screening_results.get(
        get_screening_id(), []
    )

    ranked_results = sorted(
        current_results,
        key=lambda item: (
            item.get("match_score") is not None,
            item.get("match_score") or 0
        ),
        reverse=True
    )

    has_match = any(
        result.get("match_score") is not None
        for result in ranked_results
    )

    return render_template(
        "ranking.html",
        results=ranked_results,
        total_resumes=len(ranked_results),
        has_match=has_match
    )

# ==========================================
# 16. DOWNLOAD SCREENING RESULTS
# ==========================================

@app.route("/download-results")
def download_results():

    if "user_id" not in session:

        return redirect(url_for("login"))

    screening_id = get_screening_id()

    current_results = screening_results.get(
        screening_id,
        []
    )

    if not current_results:

        flash(
            "No screening results available to download."
        )

        return redirect(url_for("upload"))

    output = io.StringIO()

    writer = csv.writer(output)

    writer.writerow([
        "Resume Filename",
        "Predicted Category",
        "Confidence (%)"
    ])

    for result in current_results:

        writer.writerow([
            result["filename"],
            result["category"],
            result["confidence"]
        ])

    output.seek(0)

    return send_file(
        io.BytesIO(
            output.getvalue().encode("utf-8")
        ),
        mimetype="text/csv",
        as_attachment=True,
        download_name="resume_screening_results.csv"
    )


# ==========================================
# 17. FILE SIZE ERROR HANDLER
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    flash("File is too large. Maximum upload size is 10 MB.")

    return redirect(url_for("upload"))


# ==========================================
# 18. RUN FLASK APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )
