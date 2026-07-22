# =============================================================================
# NutriWise AI – Personalized Nutrition Coach
# Powered by IBM watsonx.ai Granite Models
# Multi-Agent Architecture: 4 Specialized Nutrition Agents
# =============================================================================

import os
import json
from flask import Flask, request, jsonify, render_template_string, session
from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams

# =============================================================================
# Flask App Initialization
# =============================================================================
app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "nutriwise-ai-secret-2024")

# =============================================================================
# IBM watsonx.ai Configuration
# Read credentials from environment variables
# =============================================================================
WATSONX_API_KEY    = os.environ.get("WATSONX_API_KEY", "")
WATSONX_PROJECT_ID = os.environ.get("WATSONX_PROJECT_ID", "")
WATSONX_URL        = os.environ.get("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")

# =============================================================================
# IBM watsonx.ai Model – Singleton (initialized once at startup)
# Creating ModelInference once avoids re-authenticating on every request,
# which was the primary cause of slow response times.
# =============================================================================
_model: ModelInference | None = None

def get_model() -> ModelInference:
    """
    Returns the shared ModelInference instance, initializing it on first use.
    Uses module-level caching so credentials + HTTP session are reused
    across all agent calls instead of being recreated every time.
    """
    global _model
    if _model is None:
        credentials = Credentials(
            url=WATSONX_URL,
            api_key=WATSONX_API_KEY
        )
        # --- IBM watsonx.ai: Model Initialization (Granite 4 Instruct) ---
        # ibm/granite-4-h-small is the latest Granite 4 instruction-tuned model
        # available in this watsonx.ai environment.
        _model = ModelInference(
            model_id="ibm/granite-4-h-small",
            credentials=credentials,
            project_id=WATSONX_PROJECT_ID,
            params={
                GenParams.MAX_NEW_TOKENS: 600,
                GenParams.TEMPERATURE: 0.7,
                GenParams.TOP_P: 0.9,
                GenParams.REPETITION_PENALTY: 1.1,
            }
        )
    return _model

# =============================================================================
# IBM watsonx.ai Core Function
# All agents call this single reusable function to interact with Granite models
# =============================================================================
def generate_response(prompt: str) -> str:
    """
    Core IBM watsonx.ai call using Granite model.
    This function is the single entry point for all AI-generated responses
    across all four nutrition agents.
    """
    try:
        model = get_model()
        # --- IBM watsonx.ai: Generate Response ---
        response = model.generate_text(prompt=prompt)
        return response.strip() if response else "I'm sorry, I couldn't generate a response. Please try again."

    except Exception as e:
        # Reset cached model on error so next call retries initialization
        global _model
        _model = None
        return f"⚠️ IBM watsonx.ai Error: {str(e)}. Please verify your API credentials in environment variables."


# =============================================================================
# AGENT 1 – Nutrition Knowledge Agent
# Answers general nutrition and food-related questions using IBM Granite
# =============================================================================
def nutrition_knowledge_agent(question: str) -> str:
    """
    Agent 1: Nutrition Knowledge Agent
    Provides educational answers to nutrition and food-related queries.
    Routes through IBM watsonx.ai Granite model.
    """
    # Concise system + user prompt — fewer input tokens = faster response
    prompt = (
        "You are NutriWise, an expert nutrition educator. "
        "Give a clear, evidence-based answer with bullet points and practical tips. "
        "Keep the response focused and concise.\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )

    # --- IBM watsonx.ai Call: Nutrition Knowledge Agent ---
    return generate_response(prompt)


# =============================================================================
# AGENT 2 – Diet Planner Agent
# Creates personalized meal plans based on user profile using IBM Granite
# =============================================================================
def diet_planner_agent(age: str, gender: str, height: str, weight: str,
                        dietary_pref: str, activity_level: str, goal: str) -> str:
    """
    Agent 2: Diet Planner Agent
    Generates a fully personalized daily meal plan with macro targets.
    Routes through IBM watsonx.ai Granite model.
    """
    # Compact profile block keeps input tokens low for faster generation
    prompt = (
        "You are NutriWise Diet Planner, a registered dietitian. "
        "Create a concise personalized daily meal plan.\n\n"
        f"Profile: {age}yr {gender}, {height}cm, {weight}kg, "
        f"{dietary_pref}, {activity_level}, Goal: {goal}\n\n"
        "Respond with these sections only:\n"
        "### Daily Nutrition Targets (calories, protein g, carbs g, fat g)\n"
        "### Breakfast\n"
        "### Lunch\n"
        "### Snacks\n"
        "### Dinner\n"
        "### 3 Diet Tips\n\n"
        "Include Indian food options. Be specific with portions.\n\n"
        "Meal Plan:"
    )

    # --- IBM watsonx.ai Call: Diet Planner Agent ---
    return generate_response(prompt)


# =============================================================================
# AGENT 3 – Health Advisory Agent
# Provides disease-specific dietary guidance using IBM Granite
# =============================================================================
def health_advisory_agent(conditions: list) -> str:
    """
    Agent 3: Health Advisory Agent
    Generates dietary and lifestyle recommendations for specific health conditions.
    Routes through IBM watsonx.ai Granite model.
    """
    conditions_str = ", ".join(conditions) if conditions else "General Health"

    prompt = (
        "You are NutriWise Health Advisor, a clinical nutrition specialist. "
        "Give evidence-based dietary advice for the condition(s) listed below.\n\n"
        f"Condition(s): {conditions_str}\n\n"
        "Respond with these sections only:\n"
        "### Foods to Include (6 items with brief reasons)\n"
        "### Foods to Avoid (6 items with brief reasons)\n"
        "### Healthy Eating Habits (4 habits)\n"
        "### Lifestyle Recommendations (3 tips)\n"
        "### Disclaimer: Educational only. Consult a healthcare professional.\n\n"
        "Health Advisory:"
    )

    # --- IBM watsonx.ai Call: Health Advisory Agent ---
    return generate_response(prompt)


# =============================================================================
# AGENT 4 – Meal Analysis Agent
# Analyzes user-entered meals and provides nutritional feedback using IBM Granite
# =============================================================================
def meal_analysis_agent(meal_description: str) -> str:
    """
    Agent 4: Meal Analysis Agent
    Analyzes a free-text meal description and provides nutritional assessment,
    identifies deficiencies, and suggests improvements.
    Routes through IBM watsonx.ai Granite model.
    """
    prompt = (
        "You are NutriWise Meal Analyst, an expert nutritionist. "
        "Analyze the meal below and give a concise nutritional assessment.\n\n"
        f"Meal:\n{meal_description}\n\n"
        "Respond with these sections only:\n"
        "### Nutritional Overview (estimated calories + macro balance)\n"
        "### Strengths (what this meal does well)\n"
        "### Deficiencies (missing nutrients or food groups)\n"
        "### Healthier Alternatives (substitutions)\n"
        "### 4 Improvement Tips\n\n"
        "Be constructive and reference Indian food context where applicable.\n\n"
        "Meal Analysis:"
    )

    # --- IBM watsonx.ai Call: Meal Analysis Agent ---
    return generate_response(prompt)


# =============================================================================
# AGENT ORCHESTRATOR
# Routes requests to the correct specialized agent
# =============================================================================
def orchestrator(agent_type: str, payload: dict) -> str:
    """
    Agent Orchestrator: Routes incoming requests to the appropriate
    specialized nutrition agent based on the agent_type parameter.

    Agents:
      - 'nutrition_knowledge' → Agent 1
      - 'diet_planner'        → Agent 2
      - 'health_advisory'     → Agent 3
      - 'meal_analysis'       → Agent 4
    """
    if agent_type == "nutrition_knowledge":
        return nutrition_knowledge_agent(
            question=payload.get("question", "")
        )

    elif agent_type == "diet_planner":
        return diet_planner_agent(
            age=payload.get("age", ""),
            gender=payload.get("gender", ""),
            height=payload.get("height", ""),
            weight=payload.get("weight", ""),
            dietary_pref=payload.get("dietary_pref", ""),
            activity_level=payload.get("activity_level", ""),
            goal=payload.get("goal", "")
        )

    elif agent_type == "health_advisory":
        return health_advisory_agent(
            conditions=payload.get("conditions", [])
        )

    elif agent_type == "meal_analysis":
        return meal_analysis_agent(
            meal_description=payload.get("meal_description", "")
        )

    else:
        return "⚠️ Unknown agent type. Please select a valid feature."


# =============================================================================
# HTML TEMPLATE – Full Bootstrap 5 Single-Page Shell
# All pages rendered via render_template_string inside app.py
# =============================================================================

BASE_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>NutriWise AI – {{ page_title }}</title>
  <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet"/>
  <link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.css" rel="stylesheet"/>
  <style>
    :root {
      --primary:   #1a7f5e;
      --primary-d: #145f47;
      --accent:    #f4a228;
      --sidebar-w: 260px;
      --bg:        #f0f6f3;
      --card-bg:   #ffffff;
      --text:      #1c2b22;
      --muted:     #5a7268;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: "Segoe UI", system-ui, sans-serif;
           background: var(--bg); color: var(--text); }

    /* ── Sidebar ── */
    #sidebar {
      position: fixed; top: 0; left: 0; height: 100vh; width: var(--sidebar-w);
      background: linear-gradient(175deg, #0e4d35 0%, #1a7f5e 60%, #22a876 100%);
      display: flex; flex-direction: column; z-index: 1000;
      box-shadow: 3px 0 18px rgba(0,0,0,.18);
    }
    #sidebar .brand {
      padding: 24px 20px 16px;
      border-bottom: 1px solid rgba(255,255,255,.15);
    }
    #sidebar .brand h4 { color: #fff; margin: 0; font-weight: 700; font-size: 1.15rem; }
    #sidebar .brand small { color: rgba(255,255,255,.6); font-size: .75rem; }
    #sidebar nav { flex: 1; padding: 12px 0; overflow-y: auto; }
    #sidebar nav a {
      display: flex; align-items: center; gap: 12px;
      padding: 11px 22px; color: rgba(255,255,255,.78);
      text-decoration: none; font-size: .9rem; font-weight: 500;
      transition: background .2s, color .2s;
      border-left: 3px solid transparent;
    }
    #sidebar nav a:hover, #sidebar nav a.active {
      background: rgba(255,255,255,.12);
      color: #fff; border-left-color: var(--accent);
    }
    #sidebar nav a i { font-size: 1.1rem; width: 20px; text-align: center; }
    #sidebar .sidebar-footer {
      padding: 14px 20px;
      border-top: 1px solid rgba(255,255,255,.15);
      font-size: .73rem; color: rgba(255,255,255,.45); text-align: center;
    }

    /* ── Main Content ── */
    #main { margin-left: var(--sidebar-w); min-height: 100vh; }

    /* ── Top Bar ── */
    .topbar {
      background: #fff; padding: 14px 28px;
      border-bottom: 1px solid #d8e8e1;
      display: flex; align-items: center; justify-content: space-between;
      position: sticky; top: 0; z-index: 500;
      box-shadow: 0 2px 8px rgba(0,0,0,.06);
    }
    .topbar h5 { margin: 0; font-weight: 700; color: var(--primary); }
    .topbar .badge-ai {
      background: var(--primary); color: #fff;
      padding: 4px 12px; border-radius: 20px; font-size: .75rem; font-weight: 600;
    }

    /* ── Page Body ── */
    .page-body { padding: 28px; }

    /* ── Cards ── */
    .card {
      border: none; border-radius: 14px;
      box-shadow: 0 2px 12px rgba(0,0,0,.07);
      background: var(--card-bg);
    }
    .card-header-custom {
      padding: 16px 20px 12px;
      border-bottom: 1px solid #e8f0ec;
      display: flex; align-items: center; gap: 10px;
    }
    .card-header-custom .icon-wrap {
      width: 40px; height: 40px; border-radius: 10px;
      display: flex; align-items: center; justify-content: center;
      font-size: 1.2rem; flex-shrink: 0;
    }
    .card-header-custom h6 { margin: 0; font-weight: 700; font-size: .98rem; }
    .card-header-custom small { color: var(--muted); font-size: .78rem; }

    /* ── Agent Feature Cards (Home) ── */
    .agent-card {
      border-radius: 16px; padding: 28px 24px; height: 100%;
      text-decoration: none; display: block; transition: transform .2s, box-shadow .2s;
      border: 1.5px solid transparent;
    }
    .agent-card:hover { transform: translateY(-4px); box-shadow: 0 8px 24px rgba(0,0,0,.12); }
    .agent-card .agent-icon {
      width: 56px; height: 56px; border-radius: 14px;
      display: flex; align-items: center; justify-content: center;
      font-size: 1.6rem; margin-bottom: 16px;
    }
    .agent-card h5 { font-weight: 700; margin-bottom: 8px; font-size: 1rem; }
    .agent-card p  { font-size: .85rem; margin: 0; line-height: 1.55; }

    .ac-green  { background: #edfaf3; border-color: #a8dfc4; color: var(--text); }
    .ac-green .agent-icon  { background: #c6f0da; color: #1a7f5e; }
    .ac-blue   { background: #edf3ff; border-color: #a8bfef; color: var(--text); }
    .ac-blue .agent-icon   { background: #c6d6f8; color: #2d59b5; }
    .ac-orange { background: #fff6ea; border-color: #f5d49a; color: var(--text); }
    .ac-orange .agent-icon { background: #fde8b4; color: #c07a00; }
    .ac-purple { background: #f5eeff; border-color: #d4b8f5; color: var(--text); }
    .ac-purple .agent-icon { background: #e4d0fa; color: #6b2fbd; }

    /* ── Form Controls ── */
    .form-control, .form-select {
      border-radius: 9px; border: 1.5px solid #d0e0d8;
      font-size: .88rem; padding: 9px 14px;
      transition: border-color .2s, box-shadow .2s;
    }
    .form-control:focus, .form-select:focus {
      border-color: var(--primary); box-shadow: 0 0 0 3px rgba(26,127,94,.12);
    }
    textarea.form-control { resize: vertical; min-height: 100px; }
    label.form-label { font-weight: 600; font-size: .85rem; color: var(--muted); margin-bottom: 5px; }

    /* ── Buttons ── */
    .btn-primary-custom {
      background: var(--primary); color: #fff; border: none;
      border-radius: 9px; padding: 10px 24px; font-weight: 600;
      font-size: .9rem; transition: background .2s, transform .1s;
      display: inline-flex; align-items: center; gap: 8px; cursor: pointer;
    }
    .btn-primary-custom:hover { background: var(--primary-d); transform: translateY(-1px); }
    .btn-primary-custom:active { transform: translateY(0); }
    .btn-primary-custom:disabled { opacity: .6; cursor: not-allowed; transform: none; }

    /* ── AI Response Box ── */
    .ai-response {
      background: #f7fdf9; border: 1.5px solid #b8e0cc;
      border-radius: 12px; padding: 20px 22px; margin-top: 20px;
      font-size: .9rem; line-height: 1.75; display: none;
    }
    .ai-response.show { display: block; }
    .ai-response .resp-header {
      display: flex; align-items: center; gap: 8px;
      margin-bottom: 14px; padding-bottom: 10px;
      border-bottom: 1px solid #c8e8d5;
    }
    .ai-response .resp-header span { font-weight: 700; color: var(--primary); font-size: .92rem; }
    .ai-response pre {
      white-space: pre-wrap; word-break: break-word;
      font-family: inherit; margin: 0; font-size: .88rem;
    }

    /* ── Loading Spinner ── */
    .loading-overlay {
      display: none; align-items: center; gap: 10px;
      padding: 14px; color: var(--primary); font-weight: 600; font-size: .9rem;
    }
    .loading-overlay.show { display: flex; }
    .spinner-custom {
      width: 22px; height: 22px; border: 3px solid #b8e0cc;
      border-top-color: var(--primary); border-radius: 50%;
      animation: spin .7s linear infinite; flex-shrink: 0;
    }
    @keyframes spin { to { transform: rotate(360deg); } }

    /* ── Chat Interface ── */
    .chat-window {
      height: 400px; overflow-y: auto; padding: 16px;
      background: #f7fdf9; border-radius: 10px;
      border: 1.5px solid #c8e8d5; margin-bottom: 14px;
    }
    .chat-msg { margin-bottom: 14px; display: flex; gap: 10px; }
    .chat-msg.user { flex-direction: row-reverse; }
    .chat-bubble {
      max-width: 78%; padding: 11px 15px; border-radius: 14px;
      font-size: .87rem; line-height: 1.6;
    }
    .chat-msg.user .chat-bubble {
      background: var(--primary); color: #fff; border-bottom-right-radius: 4px;
    }
    .chat-msg.bot .chat-bubble {
      background: #fff; border: 1px solid #d0e8da;
      color: var(--text); border-bottom-left-radius: 4px;
    }
    .chat-avatar {
      width: 32px; height: 32px; border-radius: 50%;
      display: flex; align-items: center; justify-content: center;
      font-size: .9rem; flex-shrink: 0; align-self: flex-end;
    }
    .chat-avatar.bot { background: #1a7f5e; color: #fff; }
    .chat-avatar.user { background: #e8f5ee; color: var(--primary); }

    /* ── Condition Checkboxes ── */
    .condition-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    .condition-item {
      display: flex; align-items: center; gap: 10px; padding: 10px 14px;
      border: 1.5px solid #d0e0d8; border-radius: 10px; cursor: pointer;
      transition: border-color .2s, background .2s; font-size: .87rem; font-weight: 500;
    }
    .condition-item:hover { border-color: var(--primary); background: #edfaf3; }
    .condition-item input[type=checkbox] { accent-color: var(--primary); width: 16px; height: 16px; }

    /* ── Hero Banner ── */
    .hero-banner {
      background: linear-gradient(135deg, #0e4d35 0%, #1a7f5e 55%, #2ab87a 100%);
      border-radius: 16px; padding: 40px 36px; color: #fff; margin-bottom: 28px;
    }
    .hero-banner h2 { font-weight: 800; font-size: 1.7rem; margin-bottom: 8px; }
    .hero-banner p  { opacity: .85; margin: 0; font-size: .95rem; }
    .hero-banner .badge-ibm {
      background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.3);
      color: #fff; border-radius: 20px; padding: 4px 14px;
      font-size: .75rem; font-weight: 600; margin-top: 14px; display: inline-block;
    }

    /* ── About Page ── */
    .arch-card {
      border-radius: 14px; padding: 22px; margin-bottom: 16px;
      border-left: 4px solid var(--primary);
    }
    .arch-card h6 { font-weight: 700; margin-bottom: 6px; }
    .arch-card p  { font-size: .86rem; color: var(--muted); margin: 0; }
    .tech-pill {
      display: inline-block; background: #edfaf3; color: var(--primary);
      border: 1px solid #b8e0cc; border-radius: 20px;
      padding: 4px 12px; font-size: .78rem; font-weight: 600; margin: 3px;
    }

    /* ── Responsive ── */
    @media (max-width: 768px) {
      #sidebar { transform: translateX(-100%); transition: transform .3s; }
      #sidebar.open { transform: translateX(0); }
      #main { margin-left: 0; }
      .condition-grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>

<!-- ═══════════════════════ SIDEBAR ═══════════════════════ -->
<div id="sidebar">
  <div class="brand">
    <h4><i class="bi bi-stars"></i> NutriWise AI</h4>
    <small>Personalized Nutrition Coach</small>
  </div>
  <nav>
    <a href="/"              class="{{ 'active' if active=='home' }}">
      <i class="bi bi-house-heart-fill"></i> Home
    </a>
    <a href="/chat"          class="{{ 'active' if active=='chat' }}">
      <i class="bi bi-chat-dots-fill"></i> Nutrition Chat
    </a>
    <a href="/diet-planner"  class="{{ 'active' if active=='diet' }}">
      <i class="bi bi-calendar2-check-fill"></i> Diet Planner
    </a>
    <a href="/health-advisor" class="{{ 'active' if active=='health' }}">
      <i class="bi bi-heart-pulse-fill"></i> Health Advisor
    </a>
    <a href="/meal-analyzer" class="{{ 'active' if active=='meal' }}">
      <i class="bi bi-clipboard2-data-fill"></i> Meal Analyzer
    </a>
    <a href="/about"         class="{{ 'active' if active=='about' }}">
      <i class="bi bi-info-circle-fill"></i> About
    </a>
  </nav>
  <div class="sidebar-footer">
    Powered by IBM watsonx.ai<br/>Granite Models
  </div>
</div>

<!-- ═══════════════════════ MAIN ═══════════════════════ -->
<div id="main">
  <div class="topbar">
    <h5><i class="bi bi-{{ topbar_icon }} me-2"></i>{{ page_title }}</h5>
    <span class="badge-ai"><i class="bi bi-cpu-fill me-1"></i>IBM watsonx.ai · Granite</span>
  </div>
  <div class="page-body">
    {{ content | safe }}
  </div>
</div>

<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/js/bootstrap.bundle.min.js"></script>
<script>
  // Markdown-like formatter for AI responses
  // NOTE: regex literals written as new RegExp() strings to avoid Python
  // escape-sequence warnings when this HTML lives inside a Python str.
  function formatAIText(text) {
    text = text.replace(new RegExp("### (.*?)(\\n|$)", "g"),
                        "<h6 class='mt-3 mb-1 fw-bold text-success'>$1</h6>");
    text = text.replace(new RegExp("## (.*?)(\\n|$)",  "g"),
                        "<h5 class='mt-3 mb-1 fw-bold'>$1</h5>");
    text = text.replace(new RegExp("[*][*](.*?)[*][*]", "g"), "<strong>$1</strong>");
    text = text.replace(new RegExp("[*](.*?)[*]",       "g"), "<em>$1</em>");
    text = text.replace(new RegExp("^- (.*)", "gm"),
                        "<li class='mb-1'>$1</li>");
    text = text.replace(new RegExp("(<li[\\s\\S]*?<\\/li>)", "g"),
                        "<ul class='mb-2'>$1</ul>");
    text = text.replace(new RegExp("\\n\\n", "g"), "<br/><br/>");
    text = text.replace(new RegExp("\\n",    "g"), "<br/>");
    return text;
  }

  // Generic loader show/hide
  function showLoader(id)  { document.getElementById(id).classList.add('show'); }
  function hideLoader(id)  { document.getElementById(id).classList.remove('show'); }

  // Show AI response card
  function showResponse(boxId, html) {
    const box = document.getElementById(boxId);
    box.querySelector('.resp-body').innerHTML = html;
    box.classList.add('show');
    box.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
</script>
{{ page_scripts | safe }}
</body>
</html>
"""


# =============================================================================
# HOME PAGE CONTENT
# =============================================================================
HOME_CONTENT = """
<div class="hero-banner">
  <div class="row align-items-center">
    <div class="col-md-8">
      <h2><i class="bi bi-stars me-2"></i>Welcome to NutriWise AI</h2>
      <p>Your personalized AI-powered nutrition coach built on IBM watsonx.ai Granite Models.
         Four specialized agents work together to guide your health journey.</p>
      <span class="badge-ibm"><i class="bi bi-cpu-fill me-1"></i>IBM watsonx.ai · Multi-Agent Architecture</span>
    </div>
    <div class="col-md-4 text-end d-none d-md-block">
      <i class="bi bi-robot" style="font-size:5rem;opacity:.25;color:#fff;"></i>
    </div>
  </div>
</div>

<h6 class="fw-bold mb-3" style="color:var(--muted);letter-spacing:.05em;">
  CHOOSE YOUR AI AGENT
</h6>

<div class="row g-3 mb-4">
  <div class="col-md-6 col-lg-3">
    <a href="/chat" class="agent-card ac-green">
      <div class="agent-icon"><i class="bi bi-chat-heart-fill"></i></div>
      <h5>Nutrition Knowledge</h5>
      <p>Ask any nutrition question and get evidence-based answers from the AI.</p>
    </a>
  </div>
  <div class="col-md-6 col-lg-3">
    <a href="/diet-planner" class="agent-card ac-blue">
      <div class="agent-icon"><i class="bi bi-calendar2-check-fill"></i></div>
      <h5>Diet Planner</h5>
      <p>Get a fully personalized daily meal plan tailored to your profile and goals.</p>
    </a>
  </div>
  <div class="col-md-6 col-lg-3">
    <a href="/health-advisor" class="agent-card ac-orange">
      <div class="agent-icon"><i class="bi bi-heart-pulse-fill"></i></div>
      <h5>Health Advisor</h5>
      <p>Disease-specific dietary guidance for diabetes, hypertension, PCOS &amp; more.</p>
    </a>
  </div>
  <div class="col-md-6 col-lg-3">
    <a href="/meal-analyzer" class="agent-card ac-purple">
      <div class="agent-icon"><i class="bi bi-clipboard2-data-fill"></i></div>
      <h5>Meal Analyzer</h5>
      <p>Enter what you ate and receive a complete nutritional assessment and tips.</p>
    </a>
  </div>
</div>

<div class="row g-3">
  <div class="col-md-4">
    <div class="card p-3 d-flex flex-row align-items-center gap-3">
      <div style="width:44px;height:44px;border-radius:12px;background:#edfaf3;
                  display:flex;align-items:center;justify-content:center;
                  color:var(--primary);font-size:1.3rem;flex-shrink:0;">
        <i class="bi bi-shield-check-fill"></i>
      </div>
      <div>
        <div class="fw-bold" style="font-size:.9rem;">IBM Granite Powered</div>
        <div style="font-size:.8rem;color:var(--muted);">Enterprise-grade AI for nutrition</div>
      </div>
    </div>
  </div>
  <div class="col-md-4">
    <div class="card p-3 d-flex flex-row align-items-center gap-3">
      <div style="width:44px;height:44px;border-radius:12px;background:#edf3ff;
                  display:flex;align-items:center;justify-content:center;
                  color:#2d59b5;font-size:1.3rem;flex-shrink:0;">
        <i class="bi bi-diagram-3-fill"></i>
      </div>
      <div>
        <div class="fw-bold" style="font-size:.9rem;">4 Specialized Agents</div>
        <div style="font-size:.8rem;color:var(--muted);">Each expert in its nutrition domain</div>
      </div>
    </div>
  </div>
  <div class="col-md-4">
    <div class="card p-3 d-flex flex-row align-items-center gap-3">
      <div style="width:44px;height:44px;border-radius:12px;background:#fff6ea;
                  display:flex;align-items:center;justify-content:center;
                  color:#c07a00;font-size:1.3rem;flex-shrink:0;">
        <i class="bi bi-person-heart"></i>
      </div>
      <div>
        <div class="fw-bold" style="font-size:.9rem;">Personalized Guidance</div>
        <div style="font-size:.8rem;color:var(--muted);">Tailored to your unique health profile</div>
      </div>
    </div>
  </div>
</div>
"""

# =============================================================================
# NUTRITION CHAT PAGE CONTENT
# =============================================================================
CHAT_CONTENT = """
<div class="row justify-content-center">
  <div class="col-lg-8">
    <div class="card">
      <div class="card-header-custom">
        <div class="icon-wrap" style="background:#edfaf3;color:var(--primary);">
          <i class="bi bi-chat-heart-fill"></i>
        </div>
        <div>
          <h6>Nutrition Knowledge Agent</h6>
          <small>Ask any nutrition or food question — powered by IBM Granite</small>
        </div>
      </div>
      <div class="p-4">
        <div class="chat-window" id="chatWindow">
          <div class="chat-msg bot">
            <div class="chat-avatar bot"><i class="bi bi-robot"></i></div>
            <div class="chat-bubble">
              👋 Hello! I'm your NutriWise AI Nutrition Expert. Ask me anything about food,
              nutrients, diets, vitamins, or healthy eating habits. I'm powered by IBM watsonx.ai!
            </div>
          </div>
        </div>

        <div class="loading-overlay" id="chatLoader">
          <div class="spinner-custom"></div>
          IBM Granite is generating a response…
        </div>

        <div class="input-group mt-2">
          <input type="text" id="chatInput" class="form-control"
                 placeholder="e.g. What are the benefits of oats? Which foods are high in protein?"
                 onkeypress="if(event.key==='Enter') sendChat()"/>
          <button class="btn-primary-custom" onclick="sendChat()" id="chatBtn">
            <i class="bi bi-send-fill"></i> Ask
          </button>
        </div>

        <div class="mt-3">
          <small class="text-muted fw-semibold">Try asking:</small><br/>
          <button class="btn btn-sm btn-outline-secondary mt-1 me-1"
                  onclick="setQ('What are the benefits of oats?')">Benefits of oats</button>
          <button class="btn btn-sm btn-outline-secondary mt-1 me-1"
                  onclick="setQ('Which foods are rich in protein?')">High protein foods</button>
          <button class="btn btn-sm btn-outline-secondary mt-1 me-1"
                  onclick="setQ('Is paneer healthy for muscle gain?')">Paneer for muscle gain</button>
          <button class="btn btn-sm btn-outline-secondary mt-1"
                  onclick="setQ('What foods contain Vitamin B12?')">Vitamin B12 foods</button>
        </div>
      </div>
    </div>
  </div>
</div>
"""

CHAT_SCRIPTS = """
<script>
function setQ(q) {
  document.getElementById('chatInput').value = q;
  document.getElementById('chatInput').focus();
}

function appendMsg(text, role) {
  const win = document.getElementById('chatWindow');
  const isBot = role === 'bot';
  const div = document.createElement('div');
  div.className = 'chat-msg ' + role;
  div.innerHTML = `
    <div class="chat-avatar ${role}">
      <i class="bi ${isBot ? 'bi-robot' : 'bi-person-fill'}"></i>
    </div>
    <div class="chat-bubble">${isBot ? formatAIText(text) : text}</div>
  `;
  win.appendChild(div);
  win.scrollTop = win.scrollHeight;
}

async function sendChat() {
  const input = document.getElementById('chatInput');
  const btn   = document.getElementById('chatBtn');
  const q = input.value.trim();
  if (!q) return;

  appendMsg(q, 'user');
  input.value = '';
  btn.disabled = true;
  showLoader('chatLoader');

  try {
    const res = await fetch('/api/agent', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ agent: 'nutrition_knowledge', question: q })
    });
    const data = await res.json();
    appendMsg(data.response || data.error, 'bot');
  } catch(e) {
    appendMsg('⚠️ Network error. Please try again.', 'bot');
  } finally {
    hideLoader('chatLoader');
    btn.disabled = false;
  }
}
</script>
"""

# =============================================================================
# DIET PLANNER PAGE CONTENT
# =============================================================================
DIET_CONTENT = """
<div class="row g-4">
  <div class="col-lg-5">
    <div class="card h-100">
      <div class="card-header-custom">
        <div class="icon-wrap" style="background:#edf3ff;color:#2d59b5;">
          <i class="bi bi-person-fill-gear"></i>
        </div>
        <div>
          <h6>Your Profile</h6>
          <small>Fill in your details for a personalized plan</small>
        </div>
      </div>
      <div class="p-4">
        <div class="row g-3">
          <div class="col-6">
            <label class="form-label">Age (years)</label>
            <input type="number" id="dp_age" class="form-control" placeholder="e.g. 25" min="10" max="90"/>
          </div>
          <div class="col-6">
            <label class="form-label">Gender</label>
            <select id="dp_gender" class="form-select">
              <option value="">Select</option>
              <option>Male</option>
              <option>Female</option>
              <option>Other</option>
            </select>
          </div>
          <div class="col-6">
            <label class="form-label">Height (cm)</label>
            <input type="number" id="dp_height" class="form-control" placeholder="e.g. 170"/>
          </div>
          <div class="col-6">
            <label class="form-label">Weight (kg)</label>
            <input type="number" id="dp_weight" class="form-control" placeholder="e.g. 70"/>
          </div>
          <div class="col-12">
            <label class="form-label">Dietary Preference</label>
            <select id="dp_diet" class="form-select">
              <option value="">Select</option>
              <option>Vegetarian</option>
              <option>Vegan</option>
              <option>Non-Vegetarian</option>
              <option>Eggetarian</option>
              <option>Jain</option>
            </select>
          </div>
          <div class="col-12">
            <label class="form-label">Activity Level</label>
            <select id="dp_activity" class="form-select">
              <option value="">Select</option>
              <option>Sedentary (little/no exercise)</option>
              <option>Lightly Active (1-3 days/week)</option>
              <option>Moderately Active (3-5 days/week)</option>
              <option>Very Active (6-7 days/week)</option>
              <option>Extremely Active (athlete/physical job)</option>
            </select>
          </div>
          <div class="col-12">
            <label class="form-label">Fitness Goal</label>
            <select id="dp_goal" class="form-select">
              <option value="">Select</option>
              <option>Weight Loss</option>
              <option>Weight Gain</option>
              <option>Muscle Gain</option>
              <option>General Wellness</option>
              <option>Improve Energy Levels</option>
              <option>Better Digestion</option>
            </select>
          </div>
          <div class="col-12 mt-2">
            <button class="btn-primary-custom w-100 justify-content-center"
                    onclick="generateDietPlan()" id="dietBtn">
              <i class="bi bi-magic"></i> Generate My Meal Plan
            </button>
          </div>
        </div>
      </div>
    </div>
  </div>

  <div class="col-lg-7">
    <div class="card h-100">
      <div class="card-header-custom">
        <div class="icon-wrap" style="background:#edfaf3;color:var(--primary);">
          <i class="bi bi-calendar2-check-fill"></i>
        </div>
        <div>
          <h6>Your Personalized Meal Plan</h6>
          <small>AI-generated by IBM watsonx.ai Granite</small>
        </div>
      </div>
      <div class="p-4">
        <div class="loading-overlay" id="dietLoader">
          <div class="spinner-custom"></div>
          IBM Granite is crafting your personalized meal plan…
        </div>
        <div id="dietPlaceholder" style="color:var(--muted);font-size:.9rem;padding:20px 0;">
          <i class="bi bi-arrow-left-circle me-2"></i>
          Fill in your profile and click <strong>Generate My Meal Plan</strong> to get started.
        </div>
        <div class="ai-response" id="dietResponse">
          <div class="resp-header">
            <i class="bi bi-stars" style="color:var(--primary);font-size:1.1rem;"></i>
            <span>IBM Granite · Personalized Meal Plan</span>
          </div>
          <div class="resp-body"></div>
        </div>
      </div>
    </div>
  </div>
</div>
"""

DIET_SCRIPTS = """
<script>
async function generateDietPlan() {
  const fields = {
    age:           document.getElementById('dp_age').value.trim(),
    gender:        document.getElementById('dp_gender').value,
    height:        document.getElementById('dp_height').value.trim(),
    weight:        document.getElementById('dp_weight').value.trim(),
    dietary_pref:  document.getElementById('dp_diet').value,
    activity_level:document.getElementById('dp_activity').value,
    goal:          document.getElementById('dp_goal').value
  };

  for (const [k, v] of Object.entries(fields)) {
    if (!v) { alert('Please fill in all fields to generate your meal plan.'); return; }
  }

  document.getElementById('dietPlaceholder').style.display = 'none';
  document.getElementById('dietResponse').classList.remove('show');
  document.getElementById('dietBtn').disabled = true;
  showLoader('dietLoader');

  try {
    const res  = await fetch('/api/agent', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ agent: 'diet_planner', ...fields })
    });
    const data = await res.json();
    showResponse('dietResponse', formatAIText(data.response || data.error));
  } catch(e) {
    showResponse('dietResponse', '⚠️ Network error. Please try again.');
  } finally {
    hideLoader('dietLoader');
    document.getElementById('dietBtn').disabled = false;
  }
}
</script>
"""

# =============================================================================
# HEALTH ADVISOR PAGE CONTENT
# =============================================================================
HEALTH_CONTENT = """
<div class="row g-4">
  <div class="col-lg-5">
    <div class="card">
      <div class="card-header-custom">
        <div class="icon-wrap" style="background:#fff6ea;color:#c07a00;">
          <i class="bi bi-heart-pulse-fill"></i>
        </div>
        <div>
          <h6>Health Condition Selector</h6>
          <small>Select one or more conditions for AI-guided advice</small>
        </div>
      </div>
      <div class="p-4">
        <label class="form-label mb-3">Select Health Condition(s)</label>
        <div class="condition-grid" id="conditionGrid">
          <label class="condition-item">
            <input type="checkbox" value="Diabetes"/> 🩸 Diabetes
          </label>
          <label class="condition-item">
            <input type="checkbox" value="Hypertension"/> 💓 Hypertension
          </label>
          <label class="condition-item">
            <input type="checkbox" value="Obesity"/> ⚖️ Obesity
          </label>
          <label class="condition-item">
            <input type="checkbox" value="Heart Disease"/> ❤️ Heart Disease
          </label>
          <label class="condition-item">
            <input type="checkbox" value="PCOS"/> 🌸 PCOS
          </label>
          <label class="condition-item">
            <input type="checkbox" value="High Cholesterol"/> 🧪 High Cholesterol
          </label>
        </div>

        <div class="mt-4">
          <button class="btn-primary-custom w-100 justify-content-center"
                  onclick="getHealthAdvice()" id="healthBtn">
            <i class="bi bi-heart-pulse-fill"></i> Get Health Advisory
          </button>
        </div>

        <div class="mt-3 p-3 rounded" style="background:#fff6ea;border:1px solid #f5d49a;">
          <small style="color:#7a4f00;">
            <i class="bi bi-info-circle-fill me-1"></i>
            <strong>Disclaimer:</strong> Educational information only.
            Always consult a healthcare professional for medical advice.
          </small>
        </div>
      </div>
    </div>
  </div>

  <div class="col-lg-7">
    <div class="card">
      <div class="card-header-custom">
        <div class="icon-wrap" style="background:#edfaf3;color:var(--primary);">
          <i class="bi bi-file-medical-fill"></i>
        </div>
        <div>
          <h6>Health Advisory Report</h6>
          <small>Dietary &amp; lifestyle guidance by IBM Granite</small>
        </div>
      </div>
      <div class="p-4">
        <div class="loading-overlay" id="healthLoader">
          <div class="spinner-custom"></div>
          IBM Granite is generating your health advisory…
        </div>
        <div id="healthPlaceholder" style="color:var(--muted);font-size:.9rem;padding:20px 0;">
          <i class="bi bi-arrow-left-circle me-2"></i>
          Select health condition(s) and click <strong>Get Health Advisory</strong>.
        </div>
        <div class="ai-response" id="healthResponse">
          <div class="resp-header">
            <i class="bi bi-stars" style="color:var(--primary);font-size:1.1rem;"></i>
            <span>IBM Granite · Health Advisory</span>
          </div>
          <div class="resp-body"></div>
        </div>
      </div>
    </div>
  </div>
</div>
"""

HEALTH_SCRIPTS = """
<script>
async function getHealthAdvice() {
  const checkboxes = document.querySelectorAll('#conditionGrid input[type=checkbox]:checked');
  const conditions = Array.from(checkboxes).map(c => c.value);
  if (conditions.length === 0) {
    alert('Please select at least one health condition.'); return;
  }

  document.getElementById('healthPlaceholder').style.display = 'none';
  document.getElementById('healthResponse').classList.remove('show');
  document.getElementById('healthBtn').disabled = true;
  showLoader('healthLoader');

  try {
    const res  = await fetch('/api/agent', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ agent: 'health_advisory', conditions: conditions })
    });
    const data = await res.json();
    showResponse('healthResponse', formatAIText(data.response || data.error));
  } catch(e) {
    showResponse('healthResponse', '⚠️ Network error. Please try again.');
  } finally {
    hideLoader('healthLoader');
    document.getElementById('healthBtn').disabled = false;
  }
}
</script>
"""

# =============================================================================
# MEAL ANALYZER PAGE CONTENT
# =============================================================================
MEAL_CONTENT = """
<div class="row g-4">
  <div class="col-lg-5">
    <div class="card">
      <div class="card-header-custom">
        <div class="icon-wrap" style="background:#f5eeff;color:#6b2fbd;">
          <i class="bi bi-pencil-fill"></i>
        </div>
        <div>
          <h6>Enter Your Meals</h6>
          <small>Describe what you ate — AI will analyze it</small>
        </div>
      </div>
      <div class="p-4">
        <label class="form-label">Today's Meal Description</label>
        <textarea id="mealInput" class="form-control" rows="10"
                  placeholder="Example:
Breakfast:
2 Rotis
Dal Tadka
1 Glass Milk

Lunch:
1 Cup Rice
Paneer Curry
Salad

Snacks:
Banana
Handful of Almonds

Dinner:
Vegetable Soup
2 Rotis
Curd"></textarea>

        <button class="btn-primary-custom w-100 justify-content-center mt-3"
                onclick="analyzeMeal()" id="mealBtn">
          <i class="bi bi-search"></i> Analyze My Meals
        </button>

        <div class="mt-3 p-3 rounded" style="background:#f5eeff;border:1px solid #d4b8f5;">
          <small style="color:#4a1f8a;">
            <i class="bi bi-lightbulb-fill me-1"></i>
            The AI will estimate nutritional quality, identify strengths and
            deficiencies, and suggest improvements.
          </small>
        </div>
      </div>
    </div>
  </div>

  <div class="col-lg-7">
    <div class="card">
      <div class="card-header-custom">
        <div class="icon-wrap" style="background:#edfaf3;color:var(--primary);">
          <i class="bi bi-clipboard2-data-fill"></i>
        </div>
        <div>
          <h6>Meal Analysis Report</h6>
          <small>Nutritional assessment by IBM Granite</small>
        </div>
      </div>
      <div class="p-4">
        <div class="loading-overlay" id="mealLoader">
          <div class="spinner-custom"></div>
          IBM Granite is analyzing your meal…
        </div>
        <div id="mealPlaceholder" style="color:var(--muted);font-size:.9rem;padding:20px 0;">
          <i class="bi bi-arrow-left-circle me-2"></i>
          Enter your meals and click <strong>Analyze My Meals</strong> to get your report.
        </div>
        <div class="ai-response" id="mealResponse">
          <div class="resp-header">
            <i class="bi bi-stars" style="color:var(--primary);font-size:1.1rem;"></i>
            <span>IBM Granite · Meal Analysis Report</span>
          </div>
          <div class="resp-body"></div>
        </div>
      </div>
    </div>
  </div>
</div>
"""

MEAL_SCRIPTS = """
<script>
async function analyzeMeal() {
  const desc = document.getElementById('mealInput').value.trim();
  if (!desc) { alert('Please enter your meal description first.'); return; }

  document.getElementById('mealPlaceholder').style.display = 'none';
  document.getElementById('mealResponse').classList.remove('show');
  document.getElementById('mealBtn').disabled = true;
  showLoader('mealLoader');

  try {
    const res  = await fetch('/api/agent', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ agent: 'meal_analysis', meal_description: desc })
    });
    const data = await res.json();
    showResponse('mealResponse', formatAIText(data.response || data.error));
  } catch(e) {
    showResponse('mealResponse', '⚠️ Network error. Please try again.');
  } finally {
    hideLoader('mealLoader');
    document.getElementById('mealBtn').disabled = false;
  }
}
</script>
"""

# =============================================================================
# ABOUT PAGE CONTENT
# =============================================================================
ABOUT_CONTENT = """
<div class="row g-4">
  <div class="col-12">
    <div class="hero-banner" style="padding:28px 30px;">
      <h2 style="font-size:1.4rem;"><i class="bi bi-info-circle-fill me-2"></i>About NutriWise AI</h2>
      <p>A multi-agent AI nutrition assistant built on IBM watsonx.ai Granite Models.
         Designed for IBM hackathons, SkillsBuild showcases, and AI project demonstrations.</p>
    </div>
  </div>

  <div class="col-lg-7">
    <div class="card">
      <div class="card-header-custom">
        <div class="icon-wrap" style="background:#edfaf3;color:var(--primary);">
          <i class="bi bi-diagram-3-fill"></i>
        </div>
        <div>
          <h6>Multi-Agent Architecture</h6>
          <small>Four specialized AI agents powered by IBM Granite</small>
        </div>
      </div>
      <div class="p-4">
        <div class="arch-card" style="background:#edfaf3;">
          <h6><i class="bi bi-chat-heart-fill me-2" style="color:var(--primary);"></i>
              Agent 1 · Nutrition Knowledge Agent</h6>
          <p>Answers evidence-based nutrition questions using IBM Granite LLM. Covers food
             benefits, vitamins, minerals, superfoods, and general dietary guidance.</p>
        </div>
        <div class="arch-card" style="background:#edf3ff;border-left-color:#2d59b5;">
          <h6><i class="bi bi-calendar2-check-fill me-2" style="color:#2d59b5;"></i>
              Agent 2 · Diet Planner Agent</h6>
          <p>Generates personalized daily meal plans (Breakfast, Lunch, Snacks, Dinner)
             with macro targets based on user profile, dietary preference, and fitness goals.</p>
        </div>
        <div class="arch-card" style="background:#fff6ea;border-left-color:#c07a00;">
          <h6><i class="bi bi-heart-pulse-fill me-2" style="color:#c07a00;"></i>
              Agent 3 · Health Advisory Agent</h6>
          <p>Provides disease-specific dietary and lifestyle recommendations for Diabetes,
             Hypertension, Obesity, Heart Disease, PCOS, and High Cholesterol.</p>
        </div>
        <div class="arch-card" style="background:#f5eeff;border-left-color:#6b2fbd;">
          <h6><i class="bi bi-clipboard2-data-fill me-2" style="color:#6b2fbd;"></i>
              Agent 4 · Meal Analysis Agent</h6>
          <p>Analyzes free-text meal descriptions to identify nutritional strengths,
             deficiencies, and provides practical improvement suggestions.</p>
        </div>
      </div>
    </div>
  </div>

  <div class="col-lg-5">
    <div class="card mb-4">
      <div class="card-header-custom">
        <div class="icon-wrap" style="background:#edf3ff;color:#2d59b5;">
          <i class="bi bi-cpu-fill"></i>
        </div>
        <div>
          <h6>IBM watsonx.ai Integration</h6>
          <small>Core AI engine powering all agents</small>
        </div>
      </div>
      <div class="p-4">
        <p style="font-size:.87rem;color:var(--muted);line-height:1.7;">
          All four agents route through a single <code>generate_response()</code> function
          that calls <strong>IBM watsonx.ai Granite models</strong> via the official
          <code>ibm-watsonx-ai</code> Python SDK. Credentials are read from environment
          variables for security.
        </p>
        <div class="mb-2"><strong style="font-size:.85rem;">Model:</strong>
          <span class="tech-pill">ibm/granite-4-h-small</span>
        </div>
        <div class="mb-2"><strong style="font-size:.85rem;">SDK:</strong>
          <span class="tech-pill">ibm-watsonx-ai</span>
        </div>
        <div><strong style="font-size:.85rem;">Env Variables:</strong><br/>
          <span class="tech-pill">WATSONX_API_KEY</span>
          <span class="tech-pill">WATSONX_PROJECT_ID</span>
          <span class="tech-pill">WATSONX_URL</span>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-header-custom">
        <div class="icon-wrap" style="background:#fff6ea;color:#c07a00;">
          <i class="bi bi-stack"></i>
        </div>
        <div>
          <h6>Technology Stack</h6>
          <small>Built with modern web technologies</small>
        </div>
      </div>
      <div class="p-4">
        <span class="tech-pill">Python 3.x</span>
        <span class="tech-pill">Flask</span>
        <span class="tech-pill">IBM watsonx.ai</span>
        <span class="tech-pill">Granite LLM</span>
        <span class="tech-pill">Bootstrap 5</span>
        <span class="tech-pill">HTML5 / CSS3</span>
        <span class="tech-pill">JavaScript (ES6+)</span>
        <span class="tech-pill">REST API</span>
        <span class="tech-pill">render_template_string</span>
      </div>
    </div>
  </div>
</div>
"""


# =============================================================================
# FLASK ROUTES
# =============================================================================

def render_page(active, page_title, topbar_icon, content, scripts=""):
    return render_template_string(
        BASE_TEMPLATE,
        active=active,
        page_title=page_title,
        topbar_icon=topbar_icon,
        content=content,
        page_scripts=scripts
    )


@app.route("/")
def home():
    return render_page("home", "NutriWise AI – Home", "house-heart-fill", HOME_CONTENT)


@app.route("/chat")
def chat():
    return render_page("chat", "Nutrition Knowledge Agent", "chat-dots-fill",
                       CHAT_CONTENT, CHAT_SCRIPTS)


@app.route("/diet-planner")
def diet_planner():
    return render_page("diet", "Diet Planner Agent", "calendar2-check-fill",
                       DIET_CONTENT, DIET_SCRIPTS)


@app.route("/health-advisor")
def health_advisor():
    return render_page("health", "Health Advisory Agent", "heart-pulse-fill",
                       HEALTH_CONTENT, HEALTH_SCRIPTS)


@app.route("/meal-analyzer")
def meal_analyzer():
    return render_page("meal", "Meal Analysis Agent", "clipboard2-data-fill",
                       MEAL_CONTENT, MEAL_SCRIPTS)


@app.route("/about")
def about():
    return render_page("about", "About NutriWise AI", "info-circle-fill", ABOUT_CONTENT)


# =============================================================================
# API ENDPOINT – Agent Orchestrator
# All agent calls from the frontend are routed through this single endpoint
# =============================================================================
@app.route("/api/agent", methods=["POST"])
def api_agent():
    """
    REST API endpoint that receives frontend requests and routes them
    through the Agent Orchestrator to the appropriate IBM watsonx.ai agent.
    """
    try:
        payload    = request.get_json(force=True)
        agent_type = payload.pop("agent", "")

        # --- Orchestrator: Route to the correct IBM watsonx.ai agent ---
        response = orchestrator(agent_type, payload)
        return jsonify({"response": response, "agent": agent_type})

    except Exception as e:
        return jsonify({"error": f"Server error: {str(e)}"}), 500


# =============================================================================
# APPLICATION ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  NutriWise AI – Personalized Nutrition Coach")
    print("  Powered by IBM watsonx.ai Granite Models")
    print("=" * 60)
    print(f"  WATSONX_API_KEY    : {'SET ✓' if WATSONX_API_KEY else 'NOT SET ✗'}")
    print(f"  WATSONX_PROJECT_ID : {'SET ✓' if WATSONX_PROJECT_ID else 'NOT SET ✗'}")
    print(f"  WATSONX_URL        : {WATSONX_URL}")
    print("=" * 60)
    print("  Starting server → http://127.0.0.1:5000")
    print("=" * 60)
    # threaded=True lets Flask handle multiple requests concurrently so one
    # slow AI call does not block the entire server for other users/tabs.
    app.run(debug=True, host="0.0.0.0", port=5000, threaded=True)
