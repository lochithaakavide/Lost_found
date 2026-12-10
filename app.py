import os
import json
import uuid
from datetime import datetime
from flask import Flask, render_template, request, jsonify
from google import genai
from google.genai import types
from PIL import Image
import io

app = Flask(__name__)
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
MODEL = "gemini-2.5-flash"

# In-memory database for fast hackathon prototyping
items_db = []
matches_db = []

def run_agentic_matcher(new_item):
    """Autonomously compares a new item against opposite-type items (Lost vs Found)."""
    target_type = "found" if new_item["type"] == "lost" else "lost"
    candidates = [i for i in items_db if i["type"] == target_type and i["status"] == "open"]

    for cand in candidates:
        prompt = f"""
        You are an AI Lost & Found Detective Agent. Compare these two reports:
        Item A ({new_item['type']}): {new_item['description']} | Location: {new_item['location']} | Time: {new_item['timestamp']}
        Item B ({cand['type']}): {cand['description']} | Location: {cand['location']} | Time: {cand['timestamp']}

        Return ONLY valid JSON with:
        - "is_match": boolean (true if confidence >= 65)
        - "confidence": integer (0-100)
        - "reason": short string explaining why they match
        - "verification_questions": list of 2 specific questions to verify true ownership (based on details not obvious to a stranger)
        """
        contents = [prompt]
        if new_item.get("image_bytes"):
            contents.append(Image.open(io.BytesIO(new_item["image_bytes"])))
        if cand.get("image_bytes"):
            contents.append(Image.open(io.BytesIO(cand["image_bytes"])))

        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=contents,
                config=types.GenerateContentConfig(response_mime_type="application/json")
            )
            result = json.loads(response.text)
            if result.get("is_match"):
                match_record = {
                    "match_id": str(uuid.uuid4())[:8],
                    "lost_item": new_item if new_item["type"] == "lost" else cand,
                    "found_item": cand if new_item["type"] == "lost" else new_item,
                    "confidence": result["confidence"],
                    "reason": result["reason"],
                    "questions": result["verification_questions"],
                    "status": "pending_verification",
                    "notification": f"Alert sent to {new_item['contact']} and {cand['contact']}!"
                }
                matches_db.append(match_record)
        except Exception as e:
            print(f"Matching error: {e}")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/report", methods=["POST"])
def report_item():
    image_file = request.files.get("image")
    image_bytes = image_file.read() if image_file else None

    item = {
        "id": str(uuid.uuid4())[:8],
        "type": request.form.get("type"),  # 'lost' or 'found'
        "description": request.form.get("description"),
        "location": request.form.get("location"),
        "timestamp": request.form.get("timestamp") or datetime.now().strftime("%Y-%m-%d %H:%M"),
        "contact": request.form.get("contact"),
        "image_bytes": image_bytes,
        "status": "open"
    }
    items_db.append(item)
    run_agentic_matcher(item)
    return jsonify({"message": "Report submitted and AI Agent scanned for matches!", "id": item["id"]})

@app.route("/api/matches", methods=["GET"])
def get_matches():
    safe_matches = []
    for m in matches_db:
        safe_matches.append({
            "match_id": m["match_id"],
            "lost_desc": m["lost_item"]["description"],
            "found_desc": m["found_item"]["description"],
            "location": m["found_item"]["location"],
            "confidence": m["confidence"],
            "reason": m["reason"],
            "questions": m["questions"],
            "status": m["status"],
            "notification": m["notification"],
            "recovery_contact": m["found_item"]["contact"] if m["status"] == "verified" else "Hidden until verified"
        })
    return jsonify(safe_matches)

@app.route("/api/verify/<match_id>", methods=["POST"])
def verify_ownership(match_id):
    answers = request.json.get("answers", "")
    match = next((m for m in matches_db if m["match_id"] == match_id), None)
    if not match:
        return jsonify({"error": "Match not found"}), 404

    prompt = f"""
    Found item details: {match['found_item']['description']} at {match['found_item']['location']}.
    Questions asked: {match['questions']}
    Claimant's answers: {answers}

    Evaluate if the claimant's answers plausibly prove ownership.
    Return ONLY valid JSON: {{"verified": boolean, "feedback": "short explanation"}}
    """
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json")
    )
    result = json.loads(response.text)
    if result.get("verified"):
        match["status"] = "verified"
    return jsonify(result)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
