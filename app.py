"""
DiagnoSim — multi-page diagnostic reasoning trainer.

Wraps the "Who's That Disease?" simulator in an 8-step web flow matching the
Figma designs (setup → meet → interview → reason → assess → review → evidence
→ keep building). Session state lives in an in-memory dict keyed by a cookie.

Run:
    pip install flask openai python-dotenv numpy
    Set OPENAI_API_KEY (and optionally FLASK_SECRET_KEY, OPENAI_MODEL)
    python app.py
"""
from __future__ import annotations

import csv
import json
import os
import random
import re
import uuid
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from flask import (Flask, abort, jsonify, redirect, render_template, request,
                   session, url_for)
from openai import OpenAI

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "medquad.csv"
EMBED_CACHE_PATH = BASE_DIR / "disease_embeddings.npz"
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
EMBED_MODEL = "text-embedding-3-small"

# ---- Tuning --------------------------------------------------------------
SHUTDOWN_LEVEL = 1000000.0
SIDE_COMMENT_LEVEL = 800000.0
DISCHARGE_TRUST = 100000000
TOP_N_DISEASES = 20
MAX_QUESTIONS = 15

NEGATIVE_EMOTIONS = ("sadness", "anger", "anxiety")
ALL_EMOTIONS = ("sadness", "joy", "anger", "anxiety")
EMOTION_WORDS = {
    "sadness": "sad and down", "joy": "cheerful and happy",
    "anger": "angry and irritated", "anxiety": "anxious and nervous",
}
# ---- AI grader ----------------------------------------------------------
GRADER_MODE = os.getenv("GRADER_MODE", "ai")   # "ai" or "heuristic"
GRADER = {
    "info_max": 30,        # Information gathering & clarity
    "notes_max": 30,       # Note taking
    "dx_max": 40,          # Diagnostic reasoning
    "temperature": 0.2,
}

GRADER_SYSTEM = (
    "You are an experienced clinician-educator grading a medical student's "
    "diagnostic interview. Be strict but fair. Score the quality of reasoning "
    "and communication, not just whether the student got lucky with the final "
    "answer. Return valid JSON only."
)
# ---- Disciplines ---------------------------------------------------------
DISCIPLINES = {
    "General Practitioner": None,  # no filter
    "Cardiologist": "Cardiology",
    "Psychiatrist / Psychologist": "Psychiatry",
    "Dermatologist": "Dermatology",
    "ENT / Eye (Ophthalmology, Optometry)": "Otolaryngology (ENT)",
    "Neurologist": "Neurology",
    "Oncologist": "Oncology",
    "Gynecology & Obstetrics": "Obstetrics and Gynecology",
    "Podiatrist": "Podiatry",
    "Urologist": "Urology",
    "Allergist / Immunologist": "Allergy and Immunology",
}

DISCIPLINE_DESCRIPTIONS = {
    "Cardiology": "Diagnoses, treats, and helps prevent disorders of the heart and blood vessels.",
    "Psychiatry": "Diagnoses, treats, and helps prevent mental, emotional, and behavioral disorders.",
    "Dermatology": "Diagnoses, treats, and helps prevent conditions affecting the skin, hair, and nails.",
    "Otolaryngology (ENT)": "Diagnoses and treats conditions affecting the ears, nose, throat, and sinuses.",
    "Neurology": "Diagnoses and treats disorders of the brain, spinal cord, and nerves.",
    "Oncology": "Diagnoses and treats cancer and manages treatment side effects.",
    "Obstetrics and Gynecology": "Provides care for the female reproductive system and pregnancy.",
    "Podiatry": "Diagnoses and treats conditions affecting the feet, ankles, and lower legs.",
    "Urology": "Diagnoses and treats disorders of the urinary tract and male reproductive system.",
    "Allergy and Immunology": "Diagnoses and treats allergies and immune system disorders.",
}

PERSONAS = [
    {"name": "normi", "description": "You are a normal person"}
]
PERSONAS1 = [
    {"name": "Guarded and distrustful", "description": "You are cautious and skeptical because a previous doctor dismissed your concerns. You give short answers until the doctor earns your trust."},
    {"name": "Anxious and worried", "description": "You worry that your symptoms mean something serious. You ask for reassurance and may focus on frightening possibilities."},
    {"name": "Friendly but vague", "description": "You are pleasant and cooperative, but you struggle to describe symptoms precisely unless asked clear follow-up questions."},
    {"name": "Frustrated and impatient", "description": "You have been uncomfortable for a while and are frustrated by the process. You can still cooperate if the doctor listens respectfully."},
    {"name": "Quiet and embarrassed", "description": "You are shy and reveal details gradually. Gentle, nonjudgmental questions help you feel comfortable."},
    {"name": "Confident and direct", "description": "You speak plainly and answer directly, but you may be impatient with questions that seem repetitive."},
]

# ---- App setup -----------------------------------------------------------
app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-only-change-me")

SESSIONS: dict[str, dict] = {}
CLIENT = OpenAI()

# ---- Data loading --------------------------------------------------------
def load_disease_data(path: Path = CSV_PATH) -> dict[str, list[dict]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path.name}. Place medquad.csv beside app.py."
        )
    diseases: dict[str, list[dict]] = defaultdict(list)
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"question", "answer", "focus_area"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ValueError("CSV must include question, answer, focus_area columns.")
        for row in reader:
            disease = (row.get("focus_area") or "").strip()
            answer = (row.get("answer") or "").strip()
            if disease and answer:
                diseases[disease].append({
                    "question": (row.get("question") or "").strip(),
                    "answer": answer,
                    "source": (row.get("source") or "").strip(),
                })
    if not diseases:
        raise ValueError("No usable disease rows were found in the CSV.")
    return dict(diseases)


DISEASES = load_disease_data()

# ---- Embedding cache -----------------------------------------------------
def shorten(text: str, limit: int = 1100) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "..."


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)


def embed_texts(texts: list[str], batch_size: int = 256) -> np.ndarray:
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        resp = CLIENT.embeddings.create(model=EMBED_MODEL, input=texts[i:i + batch_size])
        vectors.extend(item.embedding for item in resp.data)
    return np.array(vectors, dtype=np.float32)


def build_disease_vectors() -> tuple[list[str], np.ndarray]:
    names = sorted(DISEASES)
    if EMBED_CACHE_PATH.exists():
        try:
            cache = np.load(EMBED_CACHE_PATH, allow_pickle=False)
            if str(cache["model"]) == EMBED_MODEL and list(cache["names"]) == names:
                return names, cache["matrix"]
        except Exception:
            pass
    texts, owners = [], []
    for idx, name in enumerate(names):
        for row in DISEASES[name]:
            texts.append(shorten(row["question"] + " : " + row["answer"], 1500))
            owners.append(idx)
    vectors = _normalize(embed_texts(texts))
    owners_arr = np.array(owners)
    matrix = np.zeros((len(names), vectors.shape[1]), dtype=np.float32)
    for idx in range(len(names)):
        matrix[idx] = vectors[owners_arr == idx].mean(axis=0)
    np.savez(EMBED_CACHE_PATH, names=np.array(names), matrix=matrix,
             model=np.array(EMBED_MODEL))
    return names, matrix


def select_disease(discipline_key: str | None, focus: str) -> str:
    discipline = DISCIPLINES.get(discipline_key or "", None)
    names = sorted(DISEASES)
    if not discipline and not focus:
        return random.choice(names)
    parts = []
    if discipline:
        parts.append(f"I want to practice as a {discipline}, which {DISCIPLINE_DESCRIPTIONS.get(discipline, '')}")
    if focus:
        parts.append(f"I want to focus on {focus} in particular.")
    query_text = " ".join(parts)
    try:
        names, matrix = build_disease_vectors()
        query = _normalize(embed_texts([query_text]))[0]
        scores = matrix @ query
        top = np.argsort(scores)[::-1][:TOP_N_DISEASES]
        return names[int(random.choice(top))]
    except Exception as exc:
        app.logger.warning("Embedding selection failed: %s", exc)
        return random.choice(names)


# ---- Model helpers -------------------------------------------------------
def call_model(system: str, user: str, temperature: float | None = None) -> str:
    kwargs = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if temperature is not None and os.getenv("USE_TEMPERATURE") == "1":
        kwargs["temperature"] = temperature
    resp = CLIENT.chat.completions.create(**kwargs)
    return resp.choices[0].message.content.strip()


def parse_json(raw: str) -> dict:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def _name_variants(disease: str) -> list[str]:
    variants = {disease.strip()}
    no_parens = re.sub(r"\(.*?\)", "", disease).strip()
    if len(no_parens) > 3:
        variants.add(no_parens)
    return sorted((v for v in variants if v), key=len, reverse=True)


def contains_diagnosis(text: str, disease: str) -> bool:
    low = text.lower()
    return any(v.lower() in low for v in _name_variants(disease))


def redact_diagnosis(text: str, disease: str) -> str:
    for variant in _name_variants(disease):
        text = re.sub(re.escape(variant), "this thing", text, flags=re.IGNORECASE)
    return text


def disease_reference(disease: str, limit_rows: int = 8) -> tuple[str, list[dict]]:
    rows = DISEASES[disease]
    preferred = [r for r in rows if any(w in r["question"].lower()
                 for w in ("symptom", "what is", "who is at risk", "causes"))]
    selected = (preferred or rows)[:limit_rows]
    text = "\n\n".join(
        f"Question: {r['question']}\nSource answer: {shorten(r['answer'], 1400)}"
        for r in selected
    )
    return text, selected

name_to_gender = {
    "Alex Morgan": "Male",
    "Jamie Parker": "Female",
    "Taylor Reed": "Female",
    "Jordan Ellis": "Male",
    "Casey Brooks": "Female",
    "Riley Bennett": "Female",
    "Sam Rivera": "Male",
    "Avery Collins": "Female",
    "Morgan Hayes": "Female",
    "Drew Mitchell": "Male",
    "Cameron Foster": "Male",
    "Quinn Bailey": "Female",
    "Skyler James": "Male",
    "Peyton Brooks": "Female",
    "Reese Anderson": "Female",
    "Blake Sullivan": "Male",
    "Rowan Cooper": "Male",
    "Charlie Bennett": "Male",
    "Dakota Price": "Female",
    "Emerson Gray": "Female",
    "Finley Carter": "Male",
    "Harper Wilson": "Female",
    "Logan Murphy": "Male",
    "Kendall Ross": "Female",
    "Parker James": "Male",
    "Sydney Clarke": "Female",
    "Jesse Thompson": "Male",
    "Robin Hayes": "Female",
    "Elliot Turner": "Male",
    "Adrian Wells": "Male",
    "Sage Peterson": "Female",
    "Micah Reynolds": "Male",
    "Bailey Morgan": "Female",
    "Jamie Lawson": "Female",
    "Frankie Dawson": "Male",
    "Noah Bennett": "Male",
    "Lennon Pierce": "Female",
    "Alexis Ward": "Female",
    "Shawn Fletcher": "Male",
    "Remy Sullivan": "Male",
    "Cody Rivers": "Male",
    "Tatum Ellis": "Female",
    "Devon Mitchell": "Male",
    "Ari Campbell": "Female",
    "Mason Cole": "Male",
    "Olivia Hart": "Female",
    "Paige Turner": "Female",
    "Will Power": "Male",
    "Justin Time": "Male"
}
    # ---- AI grading ---------------------------------------------------------
def _format_transcript(conversation: list[dict]) -> str:
    if not conversation:
        return "(no transcript — the student submitted without interviewing)"
    lines = []
    for msg in conversation:
        if msg.get("opening"):
            lines.append(f"[turn {msg['turn']}] PATIENT (opening concern): {msg['text']}")
        else:
            role = "DOCTOR" if msg["role"] == "doctor" else "PATIENT"
            lines.append(f"[turn {msg['turn']}] {role}: {msg['text']}")
    return "\n".join(lines)


def _format_pins(pins: list[dict]) -> str:
    if not pins:
        return "(none — student pinned no evidence)"
    return "\n".join(f"- {p['id']} [{p['category']}]: {p['text']}" for p in pins)


def _format_differential(differential: list[dict]) -> str:
    if not differential:
        return "(none — student listed no differential)"
    return "\n".join(
        f"- {c['name']} (student confidence {c['confidence']}%)"
        for c in differential
    )


def ai_grade_attempt(state: dict) -> dict | None:
    """Ask the model to grade the full attempt. Returns None on failure."""
    disease = state["disease"]
    assessment = state["assessment"]
    transcript = _format_transcript(state["conversation"])
    pins_text = _format_pins(state["pins"])
    diff_text = _format_differential(state["differential"])
    facts, _ = disease_reference(disease, limit_rows=4)

    info_max = GRADER["info_max"]
    notes_max = GRADER["notes_max"]
    dx_max = GRADER["dx_max"]
    total_max = info_max + notes_max + dx_max

    ended = state.get("ended_early") or "completed normally"

    prompt = f"""
You are grading a medical student's performance on a diagnostic interview
simulation. Read everything carefully. Do not inflate scores — a typical
strong attempt lands 70-85/100, not 95.

CASE CONTEXT
Target diagnosis (was hidden from the student during the interview): {disease}
Discipline: {state['discipline_key'] or 'General Practitioner'}
Patient persona the actor was playing: {state['patient']['persona']['description']}
Case outcome: {ended}
Source facts the case was built from (for your reference):
{facts}

STUDENT'S FINAL ANSWER
Diagnosis: {assessment['guess']}
Confidence: {assessment['confidence']}%
Written reasoning: {assessment['reasoning'] or '(none provided)'}

STUDENT'S DIFFERENTIAL
{diff_text}

STUDENT'S PINNED EVIDENCE
{pins_text}

FULL INTERVIEW TRANSCRIPT
{transcript}

SCORING — return integers.

1. information_gathering (0-{info_max} pts) — quality of the interview itself:
   27-30: Excellent. Open questions, complete history (onset, duration,
           severity, character, aggravating/relieving, associated symptoms,
           relevant past/family/social), good follow-up, adapted to the
           patient's cues, avoided leading questions.
   22-26: Good. Covered most key points with some gaps or minor inefficiencies.
   15-21: Adequate. Got the essentials eventually but over-relied on closed
           questions or missed components.
   8-14:  Weak. Missed major history components, jumped to conclusions, or
           made the patient uncomfortable enough to withdraw.
   0-7:   Poor. Barely asked anything, all leading/closed questions, or
           actively antagonized the patient.

2. note_taking (0-{notes_max} pts) — quality of the pinned evidence:
   If the student pinned NOTHING, score 0 and explain why notes matter.
   27-30: Excellent. Pinned precisely the load-bearing clues; skipped noise;
           coverage across the history.
   22-26: Good. Mostly relevant; a few missed or noisy pins.
   15-21: Adequate. Some relevance but missing key clues or cluttered.
   8-14:  Weak. Missed most key clues.
   0-7:   Poor. Pinned nothing, or only irrelevant statements.

3. diagnosis (0-{dx_max} pts) — soundness of diagnostic reasoning:
   36-40: Correct diagnosis, coherent written reasoning, well-calibrated
           confidence, considered alternatives.
   28-35: Correct diagnosis but reasoning thin, confidence off, or
           alternatives not considered.
   18-27: Wrong diagnosis, but the correct one was in their differential
           with reasonable justification. OR correct diagnosis with very
           weak reasoning.
   8-17:  Wrong diagnosis, correct not in differential, but the interview
           and reasoning were reasonable.
   0-7:   Wrong diagnosis, poor reasoning, or wildly off.

For each bucket, provide one sentence of SPECIFIC feedback citing concrete
turns or pinned statements (e.g. "Turn 5 — asked about onset but never
followed up on severity").

Also return:
- "strengths": array of 1-3 short strings
- "improvements": array of 1-3 short strings
- "reasoning_quality": one of "strong", "adequate", "weak", "poor"

Return ONLY this JSON object, no markdown fences, no extra text:
{{
  "information_gathering": {{"score": <int>, "feedback": "<string>"}},
  "note_taking": {{"score": <int>, "feedback": "<string>"}},
  "diagnosis": {{"score": <int>, "feedback": "<string>"}},
  "strengths": ["<string>"],
  "improvements": ["<string>"],
  "reasoning_quality": "<string>"
}}
""".strip()

    try:
        raw = call_model(GRADER_SYSTEM, prompt, temperature=GRADER["temperature"])
        result = parse_json(raw)
    except Exception as exc:
        app.logger.warning("AI grading failed: %s", exc)
        return None

    def clamp_bucket(key: str, maximum: int, default_feedback: str) -> dict:
        bucket = result.get(key) or {}
        try:
            score = int(float(bucket.get("score", 0)))
        except (TypeError, ValueError):
            score = 0
        score = max(0, min(maximum, score))
        feedback = str(bucket.get("feedback") or default_feedback).strip()
        return {"score": score, "max": maximum, "feedback": feedback}

    ig = clamp_bucket("information_gathering", info_max, "No feedback provided.")
    nt = clamp_bucket("note_taking", notes_max, "No feedback provided.")
    dx = clamp_bucket("diagnosis", dx_max, "No feedback provided.")

    def str_list(key: str) -> list[str]:
        val = result.get(key) or []
        if not isinstance(val, list):
            return []
        return [str(x).strip() for x in val if str(x).strip()][:3]

    return {
        "information_gathering": ig,
        "note_taking": nt,
        "diagnosis": dx,
        "total": ig["score"] + nt["score"] + dx["score"],
        "max": total_max,
        "strengths": str_list("strengths") or ["Completed the interview."],
        "improvements": str_list("improvements") or ["Keep practicing."],
        "reasoning_quality": str(result.get("reasoning_quality") or "adequate"),
        "source": "ai",
    }


def _fallback_grade(state: dict, correct: bool) -> dict:
    """Heuristic scoring when the AI grader is unavailable."""
    info_max = GRADER["info_max"]
    notes_max = GRADER["notes_max"]
    dx_max = GRADER["dx_max"]

    q = state["questions_asked"]
    ig = min(info_max, int(q * 2.5))
    nt = min(notes_max, len(state["pins"]) * 6)

    if correct:
        dx = dx_max - 4 if len(state["assessment"].get("reasoning", "")) < 120 else dx_max
    elif any(diagnosis_matches(c["name"], state["disease"]) for c in state["differential"]):
        dx = int(dx_max * 0.55)
    else:
        dx = int(dx_max * 0.15)

    return {
        "information_gathering": {
            "score": ig, "max": info_max,
            "feedback": f"(Heuristic only — AI grader unavailable.) You asked {q} questions.",
        },
        "note_taking": {
            "score": nt, "max": notes_max,
            "feedback": f"(Heuristic only) You pinned {len(state['pins'])} statements.",
        },
        "diagnosis": {
            "score": dx, "max": dx_max,
            "feedback": "(Heuristic only) "
                        + ("Your diagnosis matched the target."
                           if correct else "Your diagnosis did not match the target."),
        },
        "total": ig + nt + dx,
        "max": info_max + notes_max + dx_max,
        "strengths": ["Attempt recorded."],
        "improvements": ["Try again when the AI grader is available for detailed feedback."],
        "reasoning_quality": "adequate",
        "source": "heuristic",
    }
# ---- Patient creation ----------------------------------------------------
def make_patient(disease: str, doctor_role: str) -> dict:
    persona = random.choice(PERSONAS)
    name = random.choice([
    "Alex Morgan", "Jamie Parker", "Taylor Reed", "Jordan Ellis",
    "Casey Brooks", "Riley Bennett", "Sam Rivera", "Avery Collins",
    "Morgan Hayes", "Drew Mitchell", "Cameron Foster", "Quinn Bailey",
    "Skyler James", "Peyton Brooks", "Reese Anderson", "Blake Sullivan",
    "Rowan Cooper", "Charlie Bennett", "Dakota Price", "Emerson Gray",
    "Finley Carter", "Harper Wilson", "Logan Murphy", "Kendall Ross",
    "Parker James", "Sydney Clarke", "Jesse Thompson", "Robin Hayes",
    "Elliot Turner", "Adrian Wells", "Sage Peterson", "Micah Reynolds",
    "Bailey Morgan", "Jamie Lawson", "Frankie Dawson", "Noah Bennett",
    "Lennon Pierce", "Alexis Ward", "Shawn Fletcher", "Remy Sullivan",
    "Cody Rivers", "Tatum Ellis", "Devon Mitchell", "Ari Campbell",
    "Mason Cole", "Olivia Hart", "Paige Turner", "Will Power",
    "Justin Time",
    "Jordan Ellis"
    ])
    age = random.randint(18, 78)
    facts, _ = disease_reference(disease)
    prompt = f"""
Create a fictional patient profile for a medical communication training game.

Doctor's role/specialty: {doctor_role}
Hidden target disease: {disease}
Patient name: {name}, age {age}
Persona: {persona['name']} — {persona['description']}

Disease information from MedQuAD:
{facts}

Return ONLY valid JSON:
"background": brief personal/medical background that does not state the diagnosis,
"opening_symptom": one plausible initial complaint in plain everyday words,
"hidden_clues": array of 4-7 additional clues in plain everyday words (no jargon, no diagnosis names),
"trust": -1 to 1, "sadness", "joy", "anger", "anxiety": each 0 to 10.

Never include the diagnosis name or closely related conditions in any field.
""".strip()
    raw = call_model(
        "You design realistic fictional standardized patients. Follow the CSV facts and return valid JSON only.",
        prompt, temperature=0.7,
    )
    try:
        profile = parse_json(raw)
    except json.JSONDecodeError:
        raw = call_model("Return only valid JSON.", prompt, temperature=0.2)
        profile = parse_json(raw)

    def num(key: str, lo: float, hi: float, default: float) -> float:
        try:
            return max(lo, min(hi, float(profile.get(key, default))))
        except (TypeError, ValueError):
            return default

    profile["trust"] = num("trust", -1, 1, 0.0)
    for key in ALL_EMOTIONS:
        profile[key] = num(key, 0, 10, 2.0)

    clues = profile.get("hidden_clues", [])
    if not isinstance(clues, list):
        clues = []
    profile["hidden_clues"] = [redact_diagnosis(str(c), disease) for c in clues]
    profile["background"] = redact_diagnosis(str(profile.get("background", "")), disease)
    profile["opening_symptom"] = redact_diagnosis(
        str(profile.get("opening_symptom", "I have not been feeling quite right.")), disease
    )

    profile.update({
        "name": name, "age": age, "persona": persona, "disease": disease,
        "doctor_role": doctor_role, "clues_revealed": [], "turns": 0,
    })
    return profile


# ---- Emotion logic -------------------------------------------------------
def emotion_tier(profile: dict) -> tuple[str, str | None]:
    top_negative = max(NEGATIVE_EMOTIONS, key=lambda k: profile[k])
    if profile[top_negative] >= SHUTDOWN_LEVEL:
        return "shutdown", top_negative
    top_any = max(ALL_EMOTIONS, key=lambda k: profile[k])
    if profile[top_any] >= SIDE_COMMENT_LEVEL:
        return "side_comment", top_any
    return "calm", None


def looks_like_go_home(message: str) -> bool:
    low = message.lower()
    if "not " in low or "n't" in low:
        return False
    return bool(re.search(
        r"\b(you('re| are) (fine|ok|okay|healthy|good)|nothing (is )?wrong|go home|"
        r"send you home|you can leave|no need to worry)\b", low))


def update_emotions(profile: dict, doctor_message: str) -> bool:
    prompt = f"""
Track the emotional state of a fictional patient.

Personality: {profile['persona']['description']}
Current stats: {json.dumps({k: profile[k] for k in ('trust','sadness','joy','anger','anxiety')})}
Doctor's latest message: {doctor_message}

Rules:
- Trust ∈ [-1,1]; emotions ∈ [0,10].
- Empathetic + clear → trust up, distress down (0.5–2).
- Dismissive/insulting → trust down, anger/anxiety up (1.5–3).
- "tells_patient_to_go_home" is true ONLY if the doctor is dismissing the patient without workup.

Return JSON: trust, sadness, joy, anger, anxiety, tells_patient_to_go_home.
""".strip()
    try:
        updated = parse_json(call_model(
            "You are a consistent emotion-state tracker. Output JSON only.",
            prompt, 0.2))
        profile["trust"] = max(-1, min(1, float(updated["trust"])))
        for key in ALL_EMOTIONS:
            profile[key] = max(0, min(10, float(updated[key])))
        return bool(updated.get("tells_patient_to_go_home", False))
    except Exception:
        return looks_like_go_home(doctor_message)


PATIENT_SYSTEM = (
    "You are a fictional patient (a layperson with no medical training) in a medical training simulation. "
    "Stay in character. You do NOT know what condition you have and you never guess a diagnosis or name a disease. "
    "You only know your own feelings and experiences, described in everyday words."
)


def trust_guidance(trust: float) -> str:
    if trust < -0.4:
        return "You do not trust this doctor. Give short, guarded answers and hold back details."
    if trust < 0.2:
        return "You are unsure about this doctor. Answer what is asked, but do not volunteer extra detail."
    if trust < 0.6:
        return "You are fairly comfortable. Answer openly and add a little helpful detail."
    return "You trust this doctor. Be open and willing to share related details."


def patient_reply(profile: dict, doctor_message: str) -> tuple[str, str | None]:
    tells_go_home = update_emotions(profile, doctor_message)
    profile["turns"] += 1

    if profile["anger"] >= 9.5 or profile["anxiety"] >= 10 or profile["trust"] <= -0.95:
        return ("I don't feel comfortable continuing this conversation. I think I need to leave.",
                "left")

    situation = ""
    if tells_go_home:
        if profile["trust"] >= DISCHARGE_TRUST:
            return ("Oh... okay. If you say I'm fine, I'll trust you and head home. Thank you, doctor.",
                    "discharged")
        profile["trust"] = max(-1, profile["trust"] - 0.1)
        situation = ("The doctor just told you that you are fine and can go home. You do NOT trust "
                     "that enough to believe it. Push back or ask for more checking, in your own "
                     "personality. Do not leave.")

    tier, emotion = emotion_tier(profile)
    revealed = profile["clues_revealed"]
    hidden = profile.get("hidden_clues", [])
    stats_line = (f"trust={profile['trust']:.2f}, sadness={profile['sadness']:.1f}, "
                  f"joy={profile['joy']:.1f}, anger={profile['anger']:.1f}, "
                  f"anxiety={profile['anxiety']:.1f}")

    header = f"""
Roleplay the patient in a diagnostic interview. Never speak as the doctor.
Patient: {profile['name']}, age {profile['age']}
Background: {profile.get('background', '')}
Persona: {profile['persona']['description']}
Current state: {stats_line}
Doctor's latest message: {doctor_message}
""".rstrip()

    if tier == "shutdown":
        prompt = header + f"""

You are overwhelmed: extremely {EMOTION_WORDS[emotion]} ({profile[emotion]:.1f}/10).
Do NOT answer the question. Talk only about how {EMOTION_WORDS[emotion]} you feel right now.
Do not mention symptoms. Reply in 1-4 sentences, in character.
"""
    else:
        facts = "\n".join(f"- {shorten(str(x), 350)}" for x in hidden if str(x) not in revealed)
        shared = "\n".join(f"- {shorten(str(x), 350)}" for x in revealed)
        prompt = header + f"""

{trust_guidance(profile['trust'])}

Things you could reveal ONLY if relevant:
{facts or "Nothing new."}

Things already told (stay consistent):
{shared or "Nothing yet."}
"""
        if tier == "side_comment":
            prompt += f"""
Your strongest feeling is being {EMOTION_WORDS[emotion]} ({profile[emotion]:.1f}/10).
Include a short side comment about that feeling, then answer the question.
"""
        prompt += """
Answer naturally in 1-5 sentences, in everyday words, no medical jargon.
You do not know your diagnosis. Never name a disease or condition.
Do not invent new symptoms outside your clue list or background.
"""

    if situation:
        prompt += "\n" + situation + "\n"

    reply = call_model(PATIENT_SYSTEM, prompt, 0.8)

    if contains_diagnosis(reply, profile["disease"]):
        reply = call_model(
            PATIENT_SYSTEM,
            prompt + "\nIMPORTANT: Your last attempt named a condition. Do not. Try again.",
            0.8,
        )
        reply = redact_diagnosis(reply, profile["disease"])

    if tier != "shutdown":
        low = reply.lower()
        for clue in hidden:
            clue_text = str(clue)
            significant = [w for w in re.findall(r"[a-zA-Z]{5,}", clue_text.lower())
                           if w not in {"there", "which", "about", "because", "would"}]
            if significant and sum(w in low for w in significant) >= min(2, len(significant)):
                if clue_text not in revealed:
                    revealed.append(clue_text)

    return reply, None


# ---- Session helpers -----------------------------------------------------
def current_state() -> dict:
    sid = session.get("sid")
    if not sid or sid not in SESSIONS:
        abort(redirect(url_for("setup")))
    return SESSIONS[sid]


def new_state() -> None:
    sid = str(uuid.uuid4())
    session["sid"] = sid
    SESSIONS[sid] = {
        "discipline_key": None,
        "focus": "",
        "disease": None,
        "patient": None,
        "conversation": [],   # [{role, text, turn, message_id}]
        "pins": [],           # [{id, label, text, turn, category}]
        "differential": [],   # [{name, confidence, supports, against}]
        "assessment": None,   # {guess, confidence, reasoning}
        "feedback": None,     # dict computed after submit
        "status": "setup",
        "questions_asked": 0,
        "questions_budget": MAX_QUESTIONS,
        "started_at": datetime.utcnow().isoformat(),
    }


def state_summary(state: dict) -> dict:
    """Stats + counts passed to every template so progress bars stay in sync."""
    p = state["patient"] or {}
    return {
        "questions_asked": state["questions_asked"],
        "questions_budget": state["questions_budget"],
        "remaining": max(0, state["questions_budget"] - state["questions_asked"]),
        "pin_count": len(state["pins"]),
        "candidate_count": len(state["differential"]),
        "status": state["status"],
        "stats": {
            "trust": 0,
            "sadness": 0,
            "joy": 0,
            "anger": 0,
            "anxiety": 0,
        } if p else None,
    }


# ---- Routes --------------------------------------------------------------
@app.route("/")
def setup():
    # Fresh session state each time the setup screen is loaded.
    new_state()
    state = SESSIONS[session["sid"]]
    return render_template(
        "setup.html",
        step=1,
        disciplines=list(DISCIPLINES.keys()),
        disciplines_meta={k: DISCIPLINE_DESCRIPTIONS.get(v, "") if v else
                          "Common presentations across specialties."
                          for k, v in DISCIPLINES.items()},
        summary=state_summary(state),
    )


@app.post("/api/start")
def api_start():
    data = request.get_json(silent=True) or {}
    discipline_key = data.get("discipline") or "General Practitioner"
    focus = (data.get("focus") or "").strip()

    if discipline_key not in DISCIPLINES:
        return jsonify({"error": "Unknown discipline"}), 400

    state = current_state()
    state["discipline_key"] = discipline_key
    state["focus"] = focus
    doctor_role = discipline_key
    disease = select_disease(discipline_key, focus)
    state["disease"] = disease

    try:
        state["patient"] = make_patient(disease, doctor_role)
    except Exception as exc:
        app.logger.exception("make_patient failed")
        return jsonify({"error": f"Could not create patient: {exc}"}), 500

    state["conversation"] = [{
        "role": "patient",
        "text": state["patient"]["opening_symptom"],
        "turn": 0,
        "sender_name": 'Presenting',
        "message_id": str(uuid.uuid4()),
        "opening": True,
    }]
    state["status"] = "meet"
    return jsonify({"ok": True, "next": url_for("meet")})


@app.route("/meet")
def meet():
    state = current_state()
    if not state["patient"]:
        return redirect(url_for("setup"))
    return render_template(
        "meet.html",
        step=2,
        patient=state["patient"],
        discipline=state["discipline_key"],
        summary=state_summary(state),
    )


@app.post("/api/begin")
def api_begin():
    state = current_state()
    if not state["patient"]:
        return jsonify({"error": "No patient"}), 400
    state["status"] = "interview"
    return jsonify({"ok": True, "next": url_for("interview")})


@app.route("/interview")
def interview():
    state = current_state()
    if not state["patient"]:
        return redirect(url_for("setup"))
    return render_template(
        "interview.html",
        step=3,
        patient=state["patient"],
        conversation=state["conversation"],
        pins=state["pins"],
        discipline=state["discipline_key"],
        summary=state_summary(state),
    )


@app.post("/api/message")
def api_message():
    state = current_state()
    if not state["patient"]:
        return jsonify({"error": "No patient"}), 400
    if state["status"] != "interview":
        return jsonify({"error": "Not in interview"}), 400
    if state["questions_asked"] >= state["questions_budget"]:
        return jsonify({"error": "Question budget exhausted",
                        "next": url_for("reason")}), 400

    data = request.get_json(silent=True) or {}
    text = (data.get("message") or "").strip()
    if not text:
        return jsonify({"error": "Empty message"}), 400

    # Record doctor turn
    state["conversation"].append({
        "role": "doctor",
        "text": text,
        "sender_name": "Doctor",
        "turn": state["questions_asked"] * 2 + 1,
        "message_id": str(uuid.uuid4()),
    })

    try:
        reply, status = patient_reply(state["patient"], text)
    except Exception as exc:
        app.logger.exception("patient_reply failed")
        return jsonify({"error": f"Model error: {exc}"}), 500

    state["questions_asked"] += 1
    patient_turn = {
        "role": "patient",
        "sender_name": state["patient"]["name"],
        "text": reply,
        "turn": state["questions_asked"] * 2,
        "message_id": str(uuid.uuid4()),
    }
    state["conversation"].append(patient_turn)

    next_url = None
    if status in ("left", "discharged"):
        state["status"] = "ended"
        state["ended_early"] = status      # ← add this line
        next_url = url_for("review")

    return jsonify({
        "ok": True,
        "reply": patient_turn,
        "summary": state_summary(state),
        "ended": status,
        "next": next_url,
    })


@app.post("/api/pin")
def api_pin():
    state = current_state()
    data = request.get_json(silent=True) or {}
    message_id = data.get("message_id")
    label = (data.get("label") or "").strip() or "Observation"
    category = (data.get("category") or "Other").strip()

    message = next((m for m in state["conversation"]
                    if m["message_id"] == message_id), None)
    if not message:
        return jsonify({"error": "Message not found"}), 404

    pin_id = f"E{len(state['pins']) + 1}"
    state["pins"].append({
        "id": pin_id,
        "label": label,
        "text": message["text"],
        "turn": message["turn"],
        "category": category,
    })
    return jsonify({"ok": True, "pin": state["pins"][-1],
                    "summary": state_summary(state)})


@app.post("/api/unpin")
def api_unpin():
    state = current_state()
    data = request.get_json(silent=True) or {}
    pin_id = data.get("id")
    state["pins"] = [p for p in state["pins"] if p["id"] != pin_id]
    return jsonify({"ok": True, "summary": state_summary(state)})


@app.route("/reason")
def reason():
    state = current_state()
    if not state["patient"]:
        return redirect(url_for("setup"))
    state["status"] = "reason"
    return render_template(
        "reason.html",
        step=4,
        patient=state["patient"],
        pins=state["pins"],
        differential=state["differential"],
        discipline=state["discipline_key"],
        summary=state_summary(state),
    )


@app.post("/api/candidate")
def api_add_candidate():
    state = current_state()
    data = request.get_json(silent=True) or {}
    name = (data.get("name") or "").strip()
    if not name:
        return jsonify({"error": "Name required"}), 400
    if len(state["differential"]) >= 4:
        return jsonify({"error": "Maximum 4 candidates"}), 400
    state["differential"].append({
        "name": name,
        "confidence": int(data.get("confidence") or 25),
        "supports": data.get("supports") or "",
        "against": data.get("against") or "",
    })
    return jsonify({"ok": True, "differential": state["differential"],
                    "summary": state_summary(state)})


@app.post("/api/candidate/remove")
def api_remove_candidate():
    state = current_state()
    data = request.get_json(silent=True) or {}
    idx = data.get("index")
    if isinstance(idx, int) and 0 <= idx < len(state["differential"]):
        state["differential"].pop(idx)
    return jsonify({"ok": True, "differential": state["differential"],
                    "summary": state_summary(state)})


@app.route("/assess")
def assess():
    state = current_state()
    if not state["patient"]:
        return redirect(url_for("setup"))
    state["status"] = "assess"
    return render_template(
        "assess.html",
        step=5,
        patient=state["patient"],
        differential=state["differential"],
        pins=state["pins"],
        summary=state_summary(state),
    )


@app.post("/api/assess")
def api_assess():
    state = current_state()
    data = request.get_json(silent=True) or {}
    guess = (data.get("guess") or "").strip()
    try:
        confidence = max(0, min(100, int(data.get("confidence") or 50)))
    except (TypeError, ValueError):
        confidence = 50
    reasoning = (data.get("reasoning") or "").strip()

    if not guess:
        return jsonify({"error": "Diagnosis required"}), 400

    state["assessment"] = {
        "guess": guess, "confidence": confidence, "reasoning": reasoning,
    }
    state["feedback"] = build_feedback(state)
    state["status"] = "review"
    return jsonify({"ok": True, "next": url_for("review")})

def build_feedback(state: dict) -> dict:
    disease = state["disease"]
    guess = state["assessment"]["guess"]
    correct = diagnosis_matches(guess, disease)

    if GRADER_MODE == "heuristic":
        grade = _fallback_grade(state, correct)
    else:
        grade = ai_grade_attempt(state)
        if grade is None:
            grade = _fallback_grade(state, correct)

    facts, rows = disease_reference(disease)
    return {
        "correct": correct,
        "disease": disease,
        "guess": guess,
        "confidence": state["assessment"]["confidence"],
        # Legacy field names — mapped to the new buckets so old templates keep working
        "evidence_score": grade["note_taking"]["score"],
        "reasoning_score": grade["diagnosis"]["score"],
        "communication_score": grade["information_gathering"]["score"],
        "total": grade["total"],
        "questions_asked": state["questions_asked"],
        "pin_count": len(state["pins"]),
        "facts": facts,
        "records": rows,
        "pins": list(state["pins"]),
        "differential": list(state["differential"]),
        "grade": grade,
    }

def diagnosis_matches(guess: str, disease: str) -> bool:
    g = re.sub(r"[^a-z0-9 ]", "", guess.lower()).strip()
    d = re.sub(r"[^a-z0-9 ]", "", disease.lower()).strip()
    return bool(g and (g == d or g in d or d in g))


@app.route("/review")
def review():
    state = current_state()
    if not state["feedback"]:
        return redirect(url_for("reason"))
    return render_template(
        "review.html",
        step=6,
        patient=state["patient"],
        feedback=state["feedback"],
        summary=state_summary(state),
    )


@app.route("/evidence")
def evidence():
    state = current_state()
    if not state["feedback"]:
        return redirect(url_for("reason"))
    record_id = request.args.get("id", "0")
    try:
        idx = int(record_id)
    except ValueError:
        idx = 0
    records = state["feedback"]["records"]
    idx = max(0, min(idx, len(records) - 1))
    return render_template(
        "evidence.html",
        step=7,
        patient=state["patient"],
        record=records[idx],
        record_index=idx,
        record_total=len(records),
        record_id=f"MQ-{idx + 1234:05d}",
        feedback=state["feedback"],
        summary=state_summary(state),
    )


@app.route("/keep-building")
def keep_building():
    state = current_state()
    if not state["feedback"]:
        return redirect(url_for("reason"))
    return render_template(
        "keep_building.html",
        step=8,
        patient=state["patient"],
        feedback=state["feedback"],
        discipline=state["discipline_key"],
        summary=state_summary(state),
    )


@app.post("/api/retry")
def api_retry():
    """Same discipline, brand new patient + disease."""
    state = current_state()
    discipline_key = state["discipline_key"] or "General Practitioner"
    focus = state["focus"] or ""

    state["disease"] = select_disease(discipline_key, focus)
    try:
        state["patient"] = make_patient(state["disease"], discipline_key)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    state["conversation"] = [{
        "role": "patient",
        "text": state["patient"]["opening_symptom"],
        "sender_name": state["patient"]["name"],
        "turn": 0,
        "message_id": str(uuid.uuid4()),
        "opening": True,
    }]
    state["pins"] = []
    state["differential"] = []
    state["assessment"] = None
    state["feedback"] = None
    state["questions_asked"] = 0
    state["status"] = "meet"

    return jsonify({"ok": True, "next": url_for("meet")})


# ---- Boot ---------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True, port=int(os.getenv("PORT", "5000")))