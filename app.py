"""
ASBM University Attendance Management System
AI Backend - Flask + Claude Vision API
Hosted on Railway
"""

import os
import base64
import json
import re
from flask import Flask, request, jsonify
from flask_cors import CORS
import anthropic
from PIL import Image
import io

app = Flask(__name__)
CORS(app)  # Allow frontend HTML file to call this backend

# Initialize Anthropic client (uses ANTHROPIC_API_KEY environment variable automatically)
client = anthropic.Anthropic()

# ─────────────────────────────────────────────
# HELPER: Convert uploaded file to base64
# ─────────────────────────────────────────────
def file_to_base64(file_bytes, media_type):
    """Convert raw file bytes to base64 string for Claude API."""
    return base64.standard_b64encode(file_bytes).decode("utf-8")


# ─────────────────────────────────────────────
# HELPER: Convert PDF page to image if needed
# ─────────────────────────────────────────────
def pdf_first_page_to_image(pdf_bytes):
    """Convert first page of PDF to JPEG bytes for Claude Vision."""
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        page = doc[0]
        mat = fitz.Matrix(2.0, 2.0)  # 2x zoom for better quality
        pix = page.get_pixmap(matrix=mat)
        img_bytes = pix.tobytes("jpeg")
        return img_bytes, "image/jpeg"
    except Exception as e:
        raise ValueError(f"Could not convert PDF: {str(e)}")


# ─────────────────────────────────────────────
# MAIN ROUTE: Health check
# ─────────────────────────────────────────────
@app.route("/", methods=["GET"])
def health_check():
    return jsonify({
        "status": "online",
        "service": "ASBM Attendance AI Backend",
        "version": "1.0.0"
    })


# ─────────────────────────────────────────────
# MAIN ROUTE: Process attendance sheet
# ─────────────────────────────────────────────
@app.route("/process-sheet", methods=["POST"])
def process_sheet():
    """
    Receives an attendance sheet image/PDF.
    Sends it to Claude Vision API.
    Returns structured JSON with header info + student attendance data.
    """

    # ── 1. Validate request ──
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded. Please attach an image or PDF."}), 400

    uploaded_file = request.files["file"]
    filename = uploaded_file.filename.lower()

    if not filename:
        return jsonify({"error": "Empty filename."}), 400

    allowed_extensions = (".jpg", ".jpeg", ".png", ".pdf", ".webp")
    if not filename.endswith(allowed_extensions):
        return jsonify({"error": "Unsupported file type. Please upload JPG, PNG, or PDF."}), 400

    # ── 2. Read file bytes ──
    file_bytes = uploaded_file.read()

    # ── 3. Determine media type; convert PDF if needed ──
    if filename.endswith(".pdf"):
        try:
            file_bytes, media_type = pdf_first_page_to_image(file_bytes)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
    elif filename.endswith(".png"):
        media_type = "image/png"
    elif filename.endswith(".webp"):
        media_type = "image/webp"
    else:
        media_type = "image/jpeg"

    # ── 4. Convert to base64 ──
    image_b64 = file_to_base64(file_bytes, media_type)

    # ── 5. Build the Claude Vision prompt ──
    prompt = """You are analyzing an ASBM University (Bhubaneswar) attendance sheet image.

SHEET STRUCTURE:
- Header section at top with these fields: Programme, Subject, Subject Instructor, Session, Lecture Hall, Semester, Date, Time
- Two student tables side by side (LEFT table: students 1–~15, RIGHT table: students 16–~30)
- Each table has columns: SL.NO. | ROLL NO. | NAME OF THE STUDENT | SIGNATURE OF THE STUDENT
- The SIGNATURE column is where students sign. If there is any mark/scribble/signature in that cell = PRESENT. If the cell is completely blank/empty = ABSENT.
- At the bottom: "No. of Students Present" and "No. of Students Absent" fields

YOUR TASK:
1. Extract all header fields (even if some are blank, return empty string)
2. Extract EVERY student row from BOTH left and right tables
3. For each student, determine if signature column has ANY mark (present) or is completely blank (absent)
4. Assign a confidence score (0.0 to 1.0) based on how clearly you can see the signature or blank

CONFIDENCE RULES:
- 0.9–1.0: Very clearly signed / very clearly blank
- 0.7–0.89: Probably signed / probably blank but slightly unclear
- 0.5–0.69: Uncertain, needs human review
- Below 0.5: Cannot determine, flag for manual check

IMPORTANT: Return ONLY valid JSON, no explanation text before or after. Use this exact format:

{
  "header": {
    "programme": "",
    "subject": "",
    "subject_instructor": "",
    "session": "",
    "lecture_hall": "",
    "semester": "",
    "date": "",
    "time": ""
  },
  "students": [
    {
      "sl_no": 1,
      "roll_no": "BBA/2023-27/01",
      "name": "Student Name",
      "present": true,
      "confidence": 0.95,
      "confidence_label": "high",
      "needs_review": false
    }
  ],
  "summary": {
    "total_students": 29,
    "present_count": 0,
    "absent_count": 0,
    "needs_review_count": 0
  },
  "processing_notes": "Any issues or observations about image quality"
}

For confidence_label: "high" if >= 0.8, "medium" if 0.5–0.79, "low" if < 0.5
For needs_review: true if confidence < 0.8"""

    # ── 6. Call Claude Vision API ──
    try:
        message = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=4096,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": image_b64,
                            },
                        },
                        {
                            "type": "text",
                            "text": prompt
                        }
                    ],
                }
            ],
        )

        # ── 7. Extract text response ──
        response_text = message.content[0].text.strip()

        # ── 8. Clean and parse JSON ──
        # Remove any markdown code fences if present
        if response_text.startswith("```"):
            response_text = re.sub(r"^```[a-z]*\n?", "", response_text)
            response_text = re.sub(r"\n?```$", "", response_text)
            response_text = response_text.strip()

        # Parse JSON
        result = json.loads(response_text)

        # ── 9. Post-process: calculate summary if missing ──
        students = result.get("students", [])
        present = sum(1 for s in students if s.get("present"))
        absent = len(students) - present
        review = sum(1 for s in students if s.get("needs_review"))

        result["summary"] = {
            "total_students": len(students),
            "present_count": present,
            "absent_count": absent,
            "needs_review_count": review
        }

        # ── 10. Add metadata ──
        result["success"] = True
        result["model_used"] = "claude-opus-4-5"

        return jsonify(result), 200

    except json.JSONDecodeError as e:
        # Claude returned something but it's not valid JSON
        return jsonify({
            "error": "AI returned invalid response. Please try again.",
            "raw_response": response_text[:500] if 'response_text' in locals() else "No response",
            "details": str(e)
        }), 500

    except anthropic.APIError as e:
        return jsonify({
            "error": f"AI API error: {str(e)}",
            "type": "api_error"
        }), 500

    except Exception as e:
        return jsonify({
            "error": f"Unexpected error: {str(e)}",
            "type": "server_error"
        }), 500


# ─────────────────────────────────────────────
# ROUTE: Test endpoint (no image needed)
# ─────────────────────────────────────────────
@app.route("/test", methods=["GET"])
def test():
    """Quick test to verify API key is working."""
    try:
        msg = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=50,
            messages=[{"role": "user", "content": "Reply with: API connection successful"}]
        )
        return jsonify({
            "status": "success",
            "message": msg.content[0].text,
            "api_key_configured": True
        })
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e),
            "api_key_configured": False
        }), 500


# ─────────────────────────────────────────────
# Start server
# ─────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_ENV", "production") == "development"
    print(f"🚀 ASBM Attendance Backend starting on port {port}")
    app.run(host="0.0.0.0", port=port, debug=debug)
