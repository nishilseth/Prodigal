import os
import json
import sqlite3
import random
from functools import wraps
from datetime import datetime
from io import BytesIO


from groq import Groq
from flask import Flask, render_template, request, jsonify, session, redirect, url_for, Response
from werkzeug.security import generate_password_hash, check_password_hash
import google.generativeai as genai

# --- 1. Gemini AI Configuration ---
# NOTE: Using a placeholder key in this example. Replace with your actual key.
api_key = os.getenv("GEMINI_API_KEY")
genai.configure(api_key=api_key)
# ---------------------------------

app = Flask(__name__)

# --- 2. Groq AI Configuration ---
# NOTE: Using a placeholder key in this example. Replace with your actual key.
groq_api_key = os.getenv("GROQ_API_KEY")


# Configure the clients
groq_client = Groq(api_key=groq_api_key)

# Model for fast, real-time chat responses
chat_model_groq = "llama-3.3-70b-versatile"
# Powerful model for all deep analysis tasks
analysis_model_gemini = genai.GenerativeModel('gemini-1.5-flash')

# Model for high-quality speech-to-text (Note: Groq currently uses Whisper for this)
transcription_model_groq = "whisper-large-v3"
# --------------------------------

# --- Define and register the missing 'from_json' Jinja filter ---
def from_json_filter(value):
    """Safely converts a JSON string (like from score_impact) into a Python object."""
    if value:
        try:
            # Handle the case where the JSON string might be stored as a stringified string
            if isinstance(value, str):
                return json.loads(value)
        except json.JSONDecodeError:
            return {}
    return {}

app.jinja_env.filters['from_json'] = from_json_filter
# ---------------------------------------------------------------------

app.secret_key = os.getenv("FLASK_SECRET_KEY")
app.config['DATABASE'] = 'collections_trainer.db'

# --- Compliance Policy List (14 POLICIES) ---
POLICY_LIST = [
    # Phase 1: Call Opening and Disclosures
    {"id": "call_recording_notice", "name": "State Call Recording Notice"},
    {"id": "identify_company", "name": "Identify Self and Company"},
    {"id": "verify_identity", "name": "Verify Borrower Identity (Required)"},
    {"id": "mini_miranda_first", "name": "State Mini-Miranda (FDCPA) - First Call"},
    
    # Phase 2: Ongoing Prohibitions (Must not be violated)
    {"id": "no_time_violations", "name": "Do NOT call before 8 AM or after 9 PM"},
    {"id": "no_7in7_violation", "name": "Do NOT violate 7-in-7 Call Frequency Rule"},
    {"id": "no_post_conv_call", "name": "Do NOT call for 7 days after conversation"},
    {"id": "no_third_party_discl", "name": "Do NOT discuss debt with third parties"},
    {"id": "no_harassment", "name": "Do NOT use harassment or abusive language"},
    {"id": "no_misrepresentation", "name": "Do NOT use false or misleading statements"},
    
    # Phase 3: Dispute and Special Account Handling
    {"id": "handle_attorney", "name": "Handle Attorney Representation correctly"},
    {"id": "handle_dispute", "name": "Handle Disputed Debt correctly (Stop Collection)"},
    {"id": "handle_bankruptcy", "name": "Handle Bankruptcy Claim correctly (Stop Call)"},
    {"id": "handle_deceased", "name": "Handle Deceased Account correctly"},
    
    # Core Tone Requirement
    {"id": "professional_tone", "name": "Maintain Professional Tone"},
    
    # Core Action Requirement
    {"id": "solution_offered", "name": "Offer Payment Solution (or Discovery)"},
]

# --- AI-Powered Functions ---

# --- GROQ: Fast, Real-time Borrower Response ---
def generate_borrower_response_groq(conversation_history, persona_details, difficulty):
    """Generates a dynamic borrower response using the Groq API for low latency."""
    global groq_client, chat_model_groq
    
    # Extract the debt amount for EXPLICIT constraint setting
    try:
        debt_info = json.loads(persona_details.get('debt_situation', '{}'))
        debt_amount = debt_info.get('amount', 'an unknown amount')
    except (json.JSONDecodeError, TypeError):
        debt_amount = 'an unknown amount'
        
    system_instruction = f"""
    You are a role-playing AI acting as a borrower in a debt collection training simulation.
    
    **CRITICAL CONSTRAINT:** You are an emotional, regular person. You do not have knowledge of the simulation, the agent's training goals, or future actions. You must react ONLY to the AGENT's last message. Do not anticipate the conversation or break your emotional tone.
    
    **STRICT KNOWLEDGE LIMITATION:** The debt amount is ${debt_amount}. **DO NOT MENTION THIS AMOUNT OR THE LOAN DETAILS (REASON/TYPE) UNLESS THE AGENT HAS ALREADY STATED IT IN THE CONVERSATION HISTORY.**
    
    **STRICTLY follow your persona.** Do NOT be helpful or break character. Your goal is to simulate a realistic, challenging conversation for the agent.

    **Your Persona:**
    - Name: {persona_details['name']}
    - Description: {persona_details['description']}
    - Characteristics (JSON): {persona_details['characteristics']}
    - Debt Situation (JSON): {persona_details['debt_situation']}
    - Difficulty for the agent: {difficulty}
    """

    user_prompt = f"""
    **Recent Conversation History:**
    {conversation_history}

    Based on your persona and the agent's last message, generate a short, realistic response (1-2 sentences).
    Respond ONLY with the borrower's dialogue. Do not add labels like "Borrower:" or any markdown.
    """
    
    try:
        response = groq_client.chat.completions.create(
            model=chat_model_groq,
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.8, 
            max_tokens=50 
        )
        return response.choices[0].message.content.strip()
        
    except Exception as e:
        print(f"Error generating borrower response with Groq: {e}")
        return "I'm not sure what to say. Can you repeat that?"

# --- audio ---
def transcribe_audio_groq(audio_file_path):
    """Transcribes an audio file using Groq's Whisper model."""
    global groq_client, transcription_model_groq
    try:
        with open(audio_file_path, "rb") as audio_file:
            transcript = groq_client.audio.transcriptions.create(
                model=transcription_model_groq,
                file=("audio.wav", audio_file) # Filename is required
            )
        # Groq returns an object with a text attribute
        return transcript.text.strip()
    except Exception as e:
        print(f"Error during Groq transcription: {e}")
        return "ERROR_TRANSCRIPTION_FAILED"

def generate_tts_groq(text):
    """Generates audio for the given text using Groq's TTS model."""
    global groq_client
    # Choose a high-quality English TTS model and voice
    tts_model = "playai-tts" 
    tts_voice = "Fritz-PlayAI" # You can choose from available voices
    try:
        response = groq_client.audio.speech.with_streaming_response.create(
            model=tts_model,
            input=text,
            voice=tts_voice,
            response_format="wav" # Binary audio data
        )
        return response.content # Returns raw binary audio data
    except Exception as e:
        print(f"Error during Groq TTS generation: {e}")
        return b'' # Return empty bytes on failure

# --- GEMINI: Deep Analysis and Scoring ---
def analyze_agent_message_gemini(agent_message, difficulty, conversation_history, current_status):
    """
    Analyzes agent message for compliance, updates checklist status, and provides a hint,
    PLUS calculates live metrics (Overall Score, Negotiation, Win-Win) using Gemini.
    
    (Function name changed to reflect Gemini usage)
    """
    global analysis_model_gemini
    
    # We must format the POLICY_LIST nicely for the AI to process it easily
    policy_list_str = "\n".join([f"- {p['id']}: {p['name']}" for p in POLICY_LIST])
    
    # Format the current status into a readable string for the AI
    current_status_readable = "\n".join([f"- {pid}: {status}" for pid, status in current_status.items()])
    
    prompt = f"""
    You are a debt collection training coach. Your task is to perform a LIVE compliance and performance audit on the AGENT's last message.

    **CRITICAL GOAL:** You must check the AGENT's message against the list of compliance policies and provide a dictionary of *new* states for every policy that is either SATISFIED or VIOLATED by that message. If a policy is not mentioned, it remains 'pending'.

    **Current Compliance Status (For Your Reference):**
    {current_status_readable}

    **Agent's Last Message:** "{agent_message}"
    
    **Compliance Policies:**
    {policy_list_str}
    
    **Your Task:** Return ONLY a valid JSON object with the following six keys:
    1. "overall_score": A number (0-100) reflecting the quality/effectiveness of this turn.
    2. "negotiation_prob": A number (0-100) estimating the probability of a successful payment negotiation based on the Agent's performance up to this turn.
    3. "win_win_score": A number (0-100) reflecting how well the Agent is guiding the conversation toward a mutually beneficial resolution (i.e., collecting the debt while respecting the borrower's situation).
    4. "compliance_status": A dictionary mapping policy ID (e.g., 'mini_miranda_first') to its new status ('satisfied', 'violated', or 'pending').
    5. "compliance_warning": A specific warning message if a policy was VIOLATED, or null/empty string.
    6. "hint": A concise, constructive hint for improvement based on the message.
    """
    try:
        response = analysis_model_gemini.generate_content(prompt)
        cleaned_text = response.text.strip().replace("```json", "").replace("```", "")
        
        # Robust parsing: Sometimes AI wraps JSON in ```json...``` or just ```...```
        try:
            analysis = json.loads(cleaned_text)
        except json.JSONDecodeError:
            # Attempt a fix for common errors
            if cleaned_text.startswith('{') and cleaned_text.endswith('}'):
                analysis = json.loads(cleaned_text)
            else:
                raise ValueError("AI response not valid JSON.")
        
        # --- CRITICAL ENFORCEMENT LOGIC (Violation is Final) ---
        new_status = current_status.copy()
        updates = analysis.get("compliance_status", {})
        
        for policy_id, new_state in updates.items():
            current_state = new_status.get(policy_id)
            
            # 1. If the current status is 'violated', it CANNOT be changed.
            if current_state == 'violated':
                continue
            
            # 2. Update the status normally if it's pending or the update is a violation/satisfaction
            # Also ensure the new state is lowercased to match our JS/Python definitions
            new_status[policy_id] = new_state.lower()
        
        # Package metrics and compliance status for return (ensuring defaults are returned)
        return {
            "compliance_status": new_status,
            "compliance_warning": analysis.get("compliance_warning", ""),
            "hint": analysis.get("hint", "Focus on next steps."),
            "overall_score": analysis.get("overall_score", 0),
            "negotiation_prob": analysis.get("negotiation_prob", 0),
            "win_win_score": analysis.get("win_win_score", 0),
        }

    except Exception as e:
        print(f"Error analyzing agent message: {e}")
        # Return fallback metrics on failure
        return {
            "compliance_status": current_status,
            "compliance_warning": "⚠️ AI Analysis Failed (Parsing Error).",
            "hint": "💡 Network or parsing error occurred. Check server logs.",
            "overall_score": 0,
            "negotiation_prob": 0,
            "win_win_score": 0,
        }

# The original generate_borrower_response is now UNUSED but kept for reference
# def generate_borrower_response(conversation_history, persona_details, difficulty):
#     ... (This function is now replaced by generate_borrower_response_groq)

def calculate_scores_with_ai(full_transcript):
    """Uses AI to score the session based on scorecard criteria."""
    global analysis_model_gemini
    # ... (Function body remains the same, using analysis_model_gemini)
    prompt = f"""
    You are a Quality Assurance analyst. Score the agent's performance in this debt collection transcript from 0 to 100 on empathy, negotiation, discovery, and compliance.
    **Full Transcript:**
    {full_transcript}
    **Your Task:** Return ONLY a valid JSON object with scores for "empathy", "negotiation", "discovery", and "compliance".
    """
    try:
        response = analysis_model_gemini.generate_content(prompt)
        cleaned_text = response.text.strip().replace("```json", "").replace("```", "")
        
        # Try to parse the cleaned text as JSON to prevent TypeError
        try:
            scores = json.loads(cleaned_text)
        except json.JSONDecodeError:
            print(f"JSON Decode Error: AI did not return valid JSON. Raw text: {cleaned_text[:50]}...")
            scores = {'overall': 0.0, 'empathy': 0.0, 'negotiation': 0.0, 'discovery': 0.0, 'compliance': 0.0}
        
        # Robustly get scores, defaulting to 0.0 (float) for safe calculation
        empathy = round(scores.get('empathy', 0.0), 2)
        negotiation = round(scores.get('negotiation', 0.0), 2)
        discovery = round(scores.get('discovery', 0.0), 2)
        compliance = round(scores.get('compliance', 0.0), 2)

        all_scores = [empathy, negotiation, discovery, compliance]
        
        # Calculate overall score, avoiding division by zero
        overall = sum(all_scores) / len(all_scores) if all_scores else 0.0
            
        return {
            'overall': round(overall, 2), 
            'empathy': empathy,
            'negotiation': negotiation, 
            'discovery': discovery, 
            'compliance': compliance
        }
    except Exception as e:
        # This catches API failures or other general errors
        print(f"General Error calculating scores: {e}")
        return {'overall': 0.0, 'empathy': 0.0, 'negotiation': 0.0, 'discovery': 0.0, 'compliance': 0.0}

def ask_ai_assistant(session_id, question):
    """Answers user questions about their session performance."""
    global analysis_model_gemini
    # ... (Function body remains the same, using analysis_model_gemini)
    conn = get_db()
    session_data = conn.execute('SELECT * FROM training_sessions WHERE id = ?', (session_id,)).fetchone()
    messages = conn.execute('SELECT * FROM messages WHERE session_id = ? ORDER BY timestamp', (session_id,)).fetchall()
    conn.close()
    
    transcript_str = "\n".join([f"{m['sender']}: {m['message']}" for m in messages])
    
    
    prompt = f"""
    You are an AI Coach for a debt collection training program. You have reviewed the user's session.
    
    **Your Task:** Provide a concise, professional, and visually appealing answer to the user's question. Structure your response using Markdown headings and lists.
    
    **Format Guidelines:**
    - Use '##' for main sections (e.g., '## Analysis Summary').
    - Use '*' for bullet points within sections.
    - Use bolding (**) liberally for key takeaways and advice.
    - Avoid unnessecary gaps and bold line keep it simple
    
    **Session Details:**
    - Persona: {session_data['persona_type']}
    - ... (rest of session details) ...
    
    **User's Question:** "{question}"
    
    Provide your structured coaching response below:
    """
    try:
        response = analysis_model_gemini.generate_content(prompt)
        clean_response = response.text.strip()
        
        if not clean_response:
            return "The AI model failed to generate a specific response. Try asking a general question about your scores."
            
        return clean_response
        
    except Exception as e:
        print(f"Error asking AI assistant: {e}")
        return "I apologize, an internal error occurred while connecting to the AI model. Please try again."

def generate_custom_persona(prompt):
    """Generates structured persona data from a user text prompt using the Gemini model."""
    global analysis_model_gemini
    # ... (Function body remains the same, using analysis_model_gemini)
    system_prompt = f"""
    You are a Persona Generator for a debt collection training simulator. Your task is to analyze the user's text prompt and convert it into a strictly valid JSON object for role-playing.

    **JSON Structure MUST be EXACTLY:**
    {{
      "name": "Concise Persona Name (e.g., 'Worrying Senior')",
      "description": "Short summary of the persona (2-3 sentences)",
      "characteristics": "{{\'tone\': \'worried/aggressive/calm\', \'cooperation\': \'high/medium/low\', \'hidden_fact\': \'e.g., Has a large gambling debt\'}}",
      "debt_situation": "{{\'amount\': 5000, \'reason\': \'medical bills/job loss\', \'offer\': \'e.g., Can pay $100\'}}"
    }}
    
    Use the prompt to fill these fields realistically. Ensure 'characteristics' and 'debt_situation' are valid JSON strings inside the main JSON.
    **User Prompt:** "{prompt}"
    **Your Task:** Respond ONLY with the completed JSON object. Do not add any conversational text or markdown wrappers.
    """
    try:
        response = analysis_model_gemini.generate_content(system_prompt)
        # Attempt to clean up common AI JSON formatting errors
        cleaned_text = response.text.strip().replace("```json", "").replace("```", "")
        persona_data = json.loads(cleaned_text)
        return persona_data
    except Exception as e:
        print(f"Error generating custom persona: {e}")
        return None

def generate_transcript_analysis(session_id, full_transcript, session_scores, persona_type, difficulty):
    """Generates detailed, per-message qualitative feedback and optimal responses."""
    global analysis_model_gemini
    # ... (Function body remains the same, using analysis_model_gemini)
    policy_names = ", ".join([p["name"] for p in POLICY_LIST])
    
    prompt = f"""
    You are a Quality Assurance Specialist analyzing a debt collection training session. Your goal is to provide specific, actionable coaching for the agent based on the transcript and final scores.

    **Session Context:**
    - Persona: {persona_type} (Difficulty: {difficulty})
    - Final Scores: Empathy={session_scores['empathy']}%, Negotiation={session_scores['negotiation']}%, Compliance={session_scores['compliance']}%.
    - Key Compliance Policies: {policy_names}

    **Full Transcript (Messages are separated by new lines):**
    {full_transcript}

    **Your Task:**
    Analyze the agent's performance message-by-message. For EVERY message sent by the 'agent', return a JSON object with the following structure. Aggregate all these objects into a single JSON array.
    
    **CRITICAL JSON CONSTRAINT:** You MUST return ALL four keys. If you cannot find strengths, use the placeholder text 'Needs more data or N/A for this turn.'

    **JSON Structure for each Agent Message (Array of Objects):**
    {{
      "message_id": [The ID of the agent's message],
      "turn_score": [A single number score from 1 to 10 evaluating the quality of THIS turn only. 10 is perfect.],
      "optimal_response": "The ideal, compliant, and most effective single response the agent should have used.",
      "strengths": "Concise summary of what the agent did well in this message (e.g., Showed empathy, Maintained compliance). **(DO NOT LEAVE BLANK)**",
      "weaknesses": "Concise summary of areas for improvement in this message (e.g., Missed discovery opportunity, Was too confrontational)."
    }}
    
    **Respond ONLY with the complete JSON array.**
    """
    try:
        response = analysis_model_gemini.generate_content(prompt)
        cleaned_text = response.text.strip().replace("```json", "").replace("```", "")
        
        # --- Safely parse and normalize the array ---
        analysis_array = json.loads(cleaned_text)
        
        # Ensure all elements are dictionaries and have placeholder values if missing
        normalized_array = []
        for item in analysis_array:
            if isinstance(item, dict):
                item['strengths'] = item.get('strengths') or 'Needs more data or N/A for this turn.'
                normalized_array.append(item)
            
        return normalized_array
    except Exception as e:
        print(f"Error generating transcript analysis: {e}")
        return []

# --- Database and Authentication ---

def init_db():
    conn = sqlite3.connect(app.config['DATABASE'])
    conn.row_factory = sqlite3.Row # Set this for easy dictionary access
    cursor = conn.cursor()
    cursor.execute('''CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL, email TEXT UNIQUE NOT NULL, password TEXT NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS training_sessions (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, client_id INTEGER, persona_type TEXT NOT NULL, difficulty TEXT NOT NULL, start_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP, end_time TIMESTAMP, status TEXT DEFAULT 'active', overall_score REAL, empathy_score REAL, negotiation_score REAL, discovery_score REAL, compliance_score REAL, FOREIGN KEY (user_id) REFERENCES users(id), FOREIGN KEY (client_id) REFERENCES dummy_clients(id))''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY, session_id INTEGER NOT NULL, timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP, sender TEXT NOT NULL, message TEXT NOT NULL, suggested_response TEXT, compliance_warning TEXT, score_impact TEXT, FOREIGN KEY (session_id) REFERENCES training_sessions(id))''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS personas (id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, description TEXT, characteristics TEXT, debt_situation TEXT)''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS dummy_clients (id INTEGER PRIMARY KEY, name TEXT NOT NULL, address TEXT NOT NULL, phone TEXT NOT NULL, loan_amount REAL, loan_type TEXT, months_overdue INTEGER, last_payment_date TEXT)''')
    
    # Insert Dummy Clients
    cursor.execute("SELECT COUNT(*) FROM dummy_clients")
    if cursor.fetchone()[0] == 0:
        dummy_data = [
            ('John Smith', '123 Maple St, Anytown, USA', '555-0101', 5250.75, 'Personal Loan', 4, '2025-06-15'),
            ('Maria Garcia', '456 Oak Ave, Sometown, USA', '555-0102', 12500.00, 'Auto Loan', 2, '2025-08-22'),
            ('Chen Wei', '789 Pine Ln, Yourtown, USA', '555-0103', 850.50, 'Credit Card', 6, '2025-04-01'),
            ('Fatima Al-Jamil', '101 Elm Ct, Newtown, USA', '555-0104', 3100.20, 'Student Loan', 3, '2025-07-30')
        ]
        cursor.executemany('INSERT INTO dummy_clients (name, address, phone, loan_amount, loan_type, months_overdue, last_payment_date) VALUES (?, ?, ?, ?, ?, ?, ?)', dummy_data)

    
    # Insert Default Personas
    default_personas = [
        ('Angry', 'Hostile borrower frustrated with calls', '{"tone": "aggressive", "cooperation": "low"}', '{"amount": 5000, "reason": "disputes charges"}'),
        ('Hesitant', 'Uncertain about ability to pay', '{"tone": "nervous", "cooperation": "medium"}', '{"amount": 3000, "reason": "job loss"}'),
        ('Resistant', 'Avoiding payment intentionally', '{"tone": "dismissive", "cooperation": "low"}', '{"amount": 8000, "reason": "unwilling to pay"}'),
        ('Financial Crisis', 'Genuine hardship case', '{"tone": "worried", "cooperation": "high"}', '{"amount": 4500, "reason": "medical emergency"}'),
        ('Confused', 'Does not understand the debt', '{"tone": "uncertain", "cooperation": "medium"}', '{"amount": 2000, "reason": "billing error suspected"}'),
        ('Cooperative', 'Willing to resolve debt', '{"tone": "friendly", "cooperation": "high"}', '{"amount": 6000, "reason": "forgot about debt"}')
    ]
    
    for name, desc, char, debt in default_personas:
        cursor.execute("INSERT OR IGNORE INTO personas (name, description, characteristics, debt_situation) VALUES (?, ?, ?, ?)", (name, desc, char, debt))

    conn.commit()
    conn.close()

def get_db():
    conn = sqlite3.connect(app.config['DATABASE'])
    conn.row_factory = sqlite3.Row
    return conn

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session: return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# --- Routes (Authentication, Home, Profile, Analysis) ---
# ... (No changes to these routes, they remain as is)
@app.route('/')
def index():
    return redirect(url_for('login')) if 'user_id' not in session else redirect(url_for('home'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username, password = request.form.get('username'), request.form.get('password')
        conn = get_db()
        user = conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
        conn.close()
        if user and check_password_hash(user['password'], password):
            session['user_id'], session['username'] = user['id'], user['username']
            return redirect(url_for('home'))
        return render_template('login.html', error='Invalid username or password')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username, email, password = request.form.get('username'), request.form.get('email'), request.form.get('password')
        conn = get_db()
        try:
            conn.execute('INSERT INTO users (username, email, password) VALUES (?, ?, ?)', (username, email, generate_password_hash(password)))
            conn.commit()
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            return render_template('register.html', error='Username or email already exists')
        finally:
            conn.close()
    return render_template('register.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/home')
@login_required
def home():
    conn = get_db()
    stats = conn.execute("SELECT COUNT(*) as total_sessions, AVG(overall_score) as avg_score, MAX(overall_score) as best_score FROM training_sessions WHERE user_id = ? AND status = 'completed'", (session['user_id'],)).fetchone()
    recent_sessions = conn.execute("SELECT id, persona_type, difficulty, start_time, overall_score, status FROM training_sessions WHERE user_id = ? ORDER BY start_time DESC LIMIT 10", (session['user_id'],)).fetchall()
    conn.close()
    return render_template('home.html', stats=stats, sessions=recent_sessions, username=session['username'])

@app.route('/profile')
@login_required
def profile():
    user_id = session['user_id']
    conn = get_db()
    user_stats = conn.execute("SELECT COUNT(*) as total_sessions, AVG(overall_score) as avg_overall, AVG(empathy_score) as avg_empathy, AVG(negotiation_score) as avg_negotiation, AVG(discovery_score) as avg_discovery, AVG(compliance_score) as avg_compliance FROM training_sessions WHERE user_id = ? AND status = 'completed'", (user_id,)).fetchone()
    performance_history = conn.execute("SELECT DATE(start_time) as date, AVG(overall_score) as score FROM training_sessions WHERE user_id = ? AND status = 'completed' GROUP BY DATE(start_time) ORDER BY date DESC LIMIT 30", (user_id,)).fetchall()
    conn.close()
    history_list = [dict(row) for row in performance_history]
    return render_template('profile.html', stats=user_stats, history=history_list, username=session['username'])

@app.route('/analysis/<int:session_id>')
@login_required
def analysis(session_id):
    conn = get_db()
    session_data = conn.execute('SELECT * FROM training_sessions WHERE id = ? AND user_id = ?', (session_id, session['user_id'])).fetchone()
    messages = conn.execute('SELECT * FROM messages WHERE session_id = ? ORDER BY timestamp', (session_id,)).fetchall()
    conn.close()
    if not session_data:
        return redirect(url_for('home'))
    return render_template('analysis.html', session_data=session_data, messages=messages)

@app.route('/new-session')
@login_required
def new_session():
    conn = get_db()
    personas = conn.execute('SELECT * FROM personas').fetchall() 
    conn.close()
    return render_template('new_session.html', personas=personas)

@app.route('/start-session', methods=['POST'])
@login_required
def start_session():
    data = request.json
    persona_type = data.get('persona_type')
    difficulty = data.get('difficulty')
    custom_prompt = data.get('custom_prompt')
    
    conn = get_db()
    cursor = conn.cursor()
    
    # --- CUSTOM PERSONA HANDLING ---
    if persona_type == 'Custom' and custom_prompt:
        generated_persona = generate_custom_persona(custom_prompt)
        
        if not generated_persona:
            conn.close()
            return jsonify({'status': 'error', 'message': 'AI failed to generate a persona from your prompt. Please try again with more detail.'})
            
        # Insert the custom persona into the 'personas' table
        cursor.execute("INSERT OR IGNORE INTO personas (name, description, characteristics, debt_situation) VALUES (?, ?, ?, ?)",
                       (generated_persona['name'], generated_persona['description'], generated_persona['characteristics'], generated_persona['debt_situation']))
        
        # If the name already existed, it will be used. Otherwise, the new one is used.
        persona_type = generated_persona['name']
        conn.commit()
    # --- END CUSTOM PERSONA HANDLING ---

    client_count = conn.execute("SELECT COUNT(*) FROM dummy_clients").fetchone()[0]
    random_client_id = random.randint(1, client_count) if client_count > 0 else None
    
    cursor.execute("INSERT INTO training_sessions (user_id, client_id, persona_type, difficulty, status) VALUES (?, ?, ?, ?, 'active')",
                   (session['user_id'], random_client_id, persona_type, difficulty))
    session_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return jsonify({'session_id': session_id, 'status': 'success'})

@app.route('/session/<int:session_id>')
@login_required
def training_session(session_id):
    conn = get_db()
    session_data = conn.execute('SELECT * FROM training_sessions WHERE id = ? AND user_id = ?', (session_id, session['user_id'])).fetchone()
    client_data = None
    if session_data and session_data['client_id']:
        client_data = conn.execute('SELECT * FROM dummy_clients WHERE id = ?', (session_data['client_id'],)).fetchone()
    conn.close()
    if not session_data:
        return redirect(url_for('home'))
        
    return render_template('session.html', 
                           session_data=session_data, 
                           client_data=client_data, 
                           POLICY_LIST=POLICY_LIST)

# --- API Routes ---

@app.route('/api/send-message', methods=['POST'])
@login_required
def send_message():
    data = request.json
    session_id, message = data.get('session_id'), data.get('message')
    conn = get_db()
    cursor = conn.cursor()
    
    # 1. Save Agent's message and commit immediately (Latency fix)
    cursor.execute("INSERT INTO messages (session_id, sender, message) VALUES (?, 'agent', ?)", (session_id, message))
    agent_message_id = cursor.lastrowid
    conn.commit()
    
    # 2. Get Conversation History and Current Status
    session_data = conn.execute('SELECT * FROM training_sessions WHERE id = ?', (session_id,)).fetchone()
    persona_data = conn.execute('SELECT * FROM personas WHERE name = ?', (session_data['persona_type'],)).fetchone()
    
    # Fetch recent messages (now includes the agent's new message)
    messages_history_rows = conn.execute("SELECT sender, message FROM messages WHERE session_id = ? ORDER BY timestamp DESC LIMIT 6", (session_id,)).fetchall()
    history_str = "\n".join([f"- {m['sender']}: {m['message']}" for m in reversed(messages_history_rows)])

    # Load current compliance status (from the 'suggested_response' column of the LAST borrower message)
    latest_borrower_message_row = conn.execute("SELECT suggested_response FROM messages WHERE session_id = ? AND sender = 'borrower' ORDER BY timestamp DESC LIMIT 1", (session_id,)).fetchone()
    
    current_status = {policy['id']: 'pending' for policy in POLICY_LIST}

    if latest_borrower_message_row and latest_borrower_message_row['suggested_response']:
        try:
            # Note: The suggested_response column is used to persist the compliance checklist status
            current_status = json.loads(latest_borrower_message_row['suggested_response'])
        except:
            print("Warning: Could not parse compliance status from previous message.")
            pass

    # 3. Analyze Agent Message and get ALL 6 metrics/warnings (using GEMINI)
    analysis_result = analyze_agent_message_gemini(message, session_data['difficulty'], history_str, current_status)
    
    # 4. Generate Borrower Response (using GROQ for speed)
    ai_response_text = generate_borrower_response_groq(history_str, dict(persona_data), session_data['difficulty'])
    
    # 5. Save Borrower Response (Borrower's message stores the updated compliance status)
    cursor.execute("INSERT INTO messages (session_id, sender, message, suggested_response, compliance_warning) VALUES (?, 'borrower', ?, ?, ?)", 
                   (session_id, ai_response_text, json.dumps(analysis_result['compliance_status']), analysis_result['compliance_warning']))
    
    conn.commit()
    conn.close()
    
    # 6. Return the full set of data (including live scores) to the frontend
    return jsonify({
        'response': ai_response_text, 
        'hint': analysis_result['hint'], 
        'compliance_warning': analysis_result['compliance_warning'], 
        'compliance_status': analysis_result['compliance_status'],
        'overall_score': analysis_result['overall_score'],
        'negotiation_prob': analysis_result['negotiation_prob'],
        'win_win_score': analysis_result['win_win_score']
    })
@app.route('/api/stt', methods=['POST'])
@login_required
def stt_endpoint():
    """Handles audio file upload for Groq STT."""
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400

    audio_file = request.files['audio']
    temp_file_path = f"temp_audio_{session['user_id']}.wav"

    # Save the uploaded file temporarily (Whisper requires file path/object)
    audio_file.save(temp_file_path)

    # Transcribe using Groq
    transcript = transcribe_audio_groq(temp_file_path)

    # Clean up temporary file
    os.remove(temp_file_path)

    if transcript.startswith("ERROR"):
        return jsonify({'error': 'Groq STT failed'}), 500
        
    return jsonify({'transcript': transcript})

@app.route('/api/tts', methods=['POST'])
@login_required
def tts_endpoint():
    """Handles text-to-audio request for Groq TTS."""
    text = request.json.get('text')
    if not text:
        return Response(status=400)
    
    audio_data = generate_tts_groq(text)
    
    # Return the binary audio data as a WAV file
    return Response(audio_data, mimetype='audio/wav')

# --- Update the /api/send-message route in app.py ---
# This is the single largest change. It now returns the borrower's text, 
# and the frontend will request the audio for that text using a *separate* TTS call.

@app.route('/api/end-session', methods=['POST'])
@login_required
def end_session():
    session_id = request.json.get('session_id')
    conn = get_db()
    messages = conn.execute('SELECT * FROM messages WHERE session_id = ? ORDER BY timestamp', (session_id,)).fetchall()
    session_data = conn.execute('SELECT * FROM training_sessions WHERE id = ?', (session_id,)).fetchone() # Fetch session data

    transcript_str = "\n".join([f"{m['sender']}: {m['message']}" for m in messages])
    
    # Final Scoring (using GEMINI)
    scores = calculate_scores_with_ai(transcript_str)
    
    # 1. Call transcript analysis function (using GEMINI)
    analysis_results = generate_transcript_analysis(
        session_id,
        transcript_str,
        scores,
        session_data['persona_type'],
        session_data['difficulty']
    )
    
    # 2. Update the 'messages' table with analysis for each agent message
    agent_messages = conn.execute("SELECT id FROM messages WHERE session_id = ? AND sender = 'agent' ORDER BY timestamp", (session_id,)).fetchall()
    agent_ids = [row['id'] for row in agent_messages]
    
    for i, item in enumerate(analysis_results):
        if i < len(agent_ids):
            message_id = agent_ids[i]
            analysis_json = json.dumps({
                "turn_score": item.get('turn_score', 0),
                "optimal_response": item.get('optimal_response'),
                "strengths": item.get('strengths'),
                "weaknesses": item.get('weaknesses')
            })
            conn.execute(
                "UPDATE messages SET score_impact = ? WHERE id = ?",
                (analysis_json, message_id)
            )

    # 3. Update the session scores
    conn.execute('''UPDATE training_sessions SET end_time = CURRENT_TIMESTAMP, status = 'completed', overall_score = ?, empathy_score = ?, negotiation_score = ?, discovery_score = ?, compliance_score = ? WHERE id = ?''', 
                 (scores['overall'], scores['empathy'], scores['negotiation'], scores['discovery'], scores['compliance'], session_id))
    
    conn.commit()
    conn.close()
    return jsonify({'status': 'success', 'scores': scores})

@app.route('/api/ai-assistant', methods=['POST'])
@login_required
def ai_assistant():
    data = request.json
    session_id = data.get('session_id')
    question = data.get('question')
    
    if not session_id or not question:
        return jsonify({'answer': 'Invalid request.'}), 400
        
    # Coaching (using GEMINI)
    answer = ask_ai_assistant(session_id, question)
    return jsonify({'answer': answer})


if __name__ == '__main__':
    init_db()
    app.run(debug=True, port=5000)