# Prodigal — Debt Collection Training Simulator

## Project Overview

Prodigal is an AI-powered debt collection training simulator designed to help collections agents practice realistic borrower conversations in a safe training environment.

The platform combines conversational AI, compliance monitoring, live coaching, and post-session analytics to simulate professional debt collection workflows using modern large language models.

Powered by Groq and Google Gemini large language models, the application supports both chat-based and voice-based simulations with dynamic borrower personas, real-time compliance tracking, and detailed transcript analysis.

---

# Features

## Interactive Training Sessions
- Conduct realistic debt collection conversations in chat or voice mode
- Simulated AI borrowers respond dynamically based on persona behavior and conversation flow

## Persona & Difficulty Selection
- Choose from predefined borrower personalities
- Generate custom personas using AI prompts
- Multiple difficulty levels for progressive practice

## Live Compliance Tracking
- Real-time segmented compliance checklist
- Tracks:
  - Satisfied policies
  - Violated policies
  - Pending policies

## AI Coaching & Feedback
- Immediate coaching after every message
- AI-generated hints and optimal response suggestions
- Compliance warnings generated live during sessions

## Performance Analytics

Detailed scoring across:
- Empathy
- Negotiation
- Discovery
- Compliance

Includes:
- Overall performance score
- Win-win negotiation probability
- Session transcript review
- Message-by-message coaching analysis

## Voice Support
- Speech-to-text transcription using Groq Whisper
- AI-generated borrower voice responses using TTS

## User Profiles & History
- Track skill progression over time
- View historical session performance
- Access previous transcript analyses and coaching feedback

---

# Tech Stack

## Frontend
- HTML
- CSS
- JavaScript

## Backend
- Flask (Python)

## AI Models
- Groq API
- Google Gemini API

## Database
- SQLite

## Authentication
- Flask Sessions
- Werkzeug Security

---

# Project Structure

```text
Prodigal/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── templates/
├── static/
├── screenshots/
│
└── collections_trainer.db
```

---

# Installation & Setup

## Prerequisites

- Python 3.8+
- Git

SQLite is included with standard Python installations.

---

# Clone Repository

```bash
git clone https://github.com/nishilseth/Prodigal.git
cd Prodigal
```

---

# Install Dependencies

```bash
pip install -r requirements.txt
```

---

# API Configuration

Set the following environment variables before running the application.

## Windows PowerShell

```powershell
$env:GEMINI_API_KEY="your_key_here"
$env:GROQ_API_KEY="your_key_here"
$env:FLASK_SECRET_KEY="your_random_secret"
```

## Windows CMD

```cmd
set GEMINI_API_KEY=your_key_here
set GROQ_API_KEY=your_key_here
set FLASK_SECRET_KEY=your_random_secret
```

## Linux / macOS

```bash
export GEMINI_API_KEY="your_key_here"
export GROQ_API_KEY="your_key_here"
export FLASK_SECRET_KEY="your_random_secret"
```

Alternatively, API keys can be directly inserted into `app.py` for local testing purposes.

---

# Run the Application

```bash
python app.py
```

---

# Access the Application

Open your browser and visit:

```text
http://localhost:5000
```

Register a new account or log in to begin training sessions.

For best voice functionality, use the latest version of Google Chrome or Microsoft Edge.

---

# Key Features Demonstration

## Training Dashboard
- Start new training sessions
- Select personas and difficulty levels
- Access chat and voice simulation modes

## Client Dossier
- Borrower profile information
- Loan details
- Payment history
- Realistic contextual training data

## Live Metrics

Track:
- Overall turn score
- Negotiation probability
- Win-win score

during active sessions.

## Transcript Analysis

Review:
- Turn-by-turn coaching
- Compliance warnings
- Suggested optimal responses
- Strengths and weaknesses

## AI Assistant
Ask questions about session performance and receive personalized coaching feedback.

## User Profile

Monitor:
- Skill averages
- Historical performance trends
- Session analytics

---

# Compliance Policies Tracked

The simulator monitors industry-inspired compliance behaviors including:

- Call recording disclosure
- Identity verification
- Mini-Miranda compliance
- Harassment prevention
- Third-party disclosure prevention
- Bankruptcy/dispute handling
- Professional tone maintenance
- Payment solution guidance

---

# Known Limitations

## API Dependency
Valid Groq and Google Gemini API keys are required for full functionality.

## Local Database
SQLite is suitable for local development and small-scale usage but is not intended for large-scale production deployment.

## Browser Voice Support
Voice recognition and speech synthesis depend on browser support and may not function consistently across all devices.

## AI Variability
Custom personas and AI-generated analysis may vary depending on prompt quality and model behavior.

## Error Handling
Some failures currently return generic messages and could be improved with more robust validation and recovery logic.

## Training Use Only
AI-generated evaluations are designed for educational coaching purposes and should not be used for evaluating real-world debt collection operations.

---

# Future Improvements

- PostgreSQL support
- Docker deployment support
- Real-time sentiment analysis
- Multi-agent simulations
- Enhanced compliance rule engine
- Advanced analytics dashboard
- Session comparison tools
- Cloud deployment integration

---
