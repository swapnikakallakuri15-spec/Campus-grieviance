# ═══════════════════════════════════════════════════════════════
#  CHATBOT ROUTE
# ═══════════════════════════════════════════════════════════════

@app.route('/api/chat', methods=['POST'])
def api_chat():
    if 'user_id' not in session:
        return jsonify({'error': 'Login required'}), 401

    data     = request.get_json() or {}
    messages = data.get('messages', [])
    if not messages:
        return jsonify({'error': 'No messages provided'}), 400

    user_question = messages[-1].get('content', '').strip()

    # ── Live DB stats ──────────────────────────────────────────
    conn = get_db(); cur = conn.cursor()
    cur.execute("SELECT COUNT(*) AS c FROM grievances WHERE status='pending'")
    stat_pending = cur.fetchone()['c']
    cur.execute("SELECT COUNT(*) AS c FROM grievances WHERE status='resolved'")
    stat_resolved = cur.fetchone()['c']
    cur.execute("SELECT COUNT(*) AS c FROM grievances WHERE status='escalated'")
    stat_escalated = cur.fetchone()['c']
    cur.execute("SELECT COUNT(*) AS c FROM grievances")
    stat_total = cur.fetchone()['c']
    cur.execute("SELECT COUNT(*) AS c FROM lost_found WHERE type='lost' AND status='open'")
    stat_lost = cur.fetchone()['c']
    cur.execute("SELECT COUNT(*) AS c FROM lost_found WHERE type='found' AND status='open'")
    stat_found = cur.fetchone()['c']
    cur.execute("SELECT COUNT(*) AS c FROM lost_found WHERE status='claimed'")
    stat_claimed = cur.fetchone()['c']
    cur.execute("""SELECT category, COUNT(*) AS c FROM grievances
                   WHERE category != '' GROUP BY category ORDER BY c DESC LIMIT 1""")
    top_row = cur.fetchone()
    top_cat = top_row['category'] if top_row else 'None yet'
    conn.close()

    user_name = session.get('user_name', 'Student')
    user_role = session.get('user_role', 'student')

    # ── Try Gemini with retry on quota/busy errors ─────────────
    gemini_key = os.environ.get('GEMINI_API_KEY', '')
    if gemini_key:
        system_prompt = f"""You are CampusAI Assistant, a friendly AI built into a college campus management system.
You help students and staff with grievances, lost & found, campus facilities, and general campus life.

LIVE DATABASE STATS:
- Total grievances: {stat_total} | Pending: {stat_pending} | Resolved: {stat_resolved} | Escalated: {stat_escalated}
- Open lost reports: {stat_lost} | Unclaimed found items: {stat_found} | Successfully matched: {stat_claimed}
- Most reported category: {top_cat}
- Auto-escalation after: {ESCALATION_DAYS} days pending

CAMPUS LOCATIONS: Library, Canteen, Administrative Building, Auditorium, Principal Office,
University Examination Branch, J Hub, CSE/ECE/EEE/Civil/Mechanical/Chemical Departments,
CRC, Hostel, Sports Complex.

GRIEVANCE CATEGORIES: Infrastructure/IT, Academic, Hostel, Canteen/Food, Transport,
Medical/Health, Fee/Finance, Harassment/Conduct, Sports/Facilities, Administration.

USER: {user_name} ({user_role})

RULES:
- Be warm, concise, helpful. Max 120 words unless detail is truly needed.
- Use the live stats above when asked — never make up numbers.
- Use simple markdown: **bold** for key terms, bullet points for lists.
- If asked about a specific grievance ID you cannot access, say so and direct them to the dashboard.
- Politely redirect off-topic questions back to campus matters.
"""
        try:
            import google.generativeai as genai
            genai.configure(api_key=gemini_key)
            model = genai.GenerativeModel(
                model_name='gemini-1.5-flash',
                system_instruction=system_prompt,
            )

            # Build conversation history
            history = []
            for msg in messages[:-1]:
                role = 'model' if msg['role'] == 'assistant' else 'user'
                history.append({'role': role, 'parts': [msg['content']]})

            # Retry up to 2 times on quota/busy errors
            last_err = None
            for attempt in range(2):
                try:
                    chat     = model.start_chat(history=history)
                    response = chat.send_message(user_question)
                    return jsonify({
                        'ok':     True,
                        'reply':  response.text.strip(),
                        'engine': 'gemini'
                    })
                except Exception as e:
                    last_err  = str(e).lower()
                    # Only retry on quota/busy errors
                    if any(x in last_err for x in ['quota', 'resource', '429', 'busy', 'exhausted']):
                        if attempt == 0:
                            _time.sleep(2)   # wait 2 seconds then retry once
                        continue
                    else:
                        break   # non-quota error — don't retry, go to fallback

            print(f'[chatbot] Gemini failed after retries: {last_err} — using local fallback')

        except Exception as e:
            print(f'[chatbot] Gemini setup error: {e} — using local fallback')

    # ── Local fallback: TF-IDF + keyword rules ─────────────────
    return _local_chatbot(
        user_question,
        stat_pending, stat_resolved, stat_escalated,
        stat_lost, stat_found, stat_claimed
    )


# ── LOCAL CHATBOT ENGINE ───────────────────────────────────────
_QA_PAIRS = [
    (["how do i submit a grievance", "how to file a complaint", "raise a complaint",
      "submit grievance", "new grievance", "file a grievance", "how do i complain"],
     "To submit a grievance:\n1. Click **✏️ Submit Grievance** in the sidebar\n2. Pick your category\n3. Fill in subject, description, location and date\n4. Hit Submit — you'll get a reference number.\nTrack it anytime under **My Grievances**."),

    (["track grievance", "check grievance status", "where is my complaint",
      "grievance update", "my grievance", "status of my complaint"],
     "Go to **My Grievances** in the sidebar. Statuses:\n• **Pending** — waiting for admin\n• **In Review** — being worked on\n• **Resolved** — done!\n• **Escalated** — auto-escalated after too long"),

    (["what is escalation", "auto escalate", "when does grievance escalate",
      "escalation policy", "escalated grievance"],
     f"If a grievance stays **Pending** for more than **{ESCALATION_DAYS} days**, it is automatically escalated to senior administration. You'll get a notification."),

    (["how to report lost item", "i lost something", "lost my bag", "report lost",
      "lost item", "missing item"],
     "Go to **Lost & Found → Post an Item**, select **Lost**, fill in details like category, color, location and date. Our AI scans found items for matches automatically."),

    (["how to report found item", "i found something", "found item",
      "report found", "found a bag"],
     "Go to **Lost & Found → Post an Item**, select **Found**, upload a photo (required), add locker number if stored. AI checks for matching lost reports instantly."),

    (["how does ai matching work", "ai matches", "how are items matched",
      "matching algorithm", "tfidf", "gemini matching"],
     "The matcher uses:\n• **TF-IDF text similarity** on titles & descriptions\n• **Rule-based scoring** for color, category, location, date\n• **Gemini Vision** to compare photos visually\nMatches above 35% appear in the AI Matches panel."),

    (["anonymous message", "contact poster", "message the owner",
      "send message", "anonymous chat"],
     "Click **I Found It** or **I Lost It** on any item. A private chat opens — **neither person ever sees the other's identity**."),

    (["hostel problem", "hostel complaint", "warden", "room issue"],
     "Submit under **Hostel** category → goes to **Hostel Warden** / **Hostel Management**. Include room/block details."),

    (["canteen complaint", "food problem", "bad food", "cafeteria"],
     "Use **Canteen / Food** category → **Food Committee** reviews it. Mention date, time and specific issue."),

    (["wifi", "internet", "network issue", "computer lab", "it problem"],
     "Submit under **Infrastructure / IT** → **IT Department** / **Network Team** assigned. Include location and time."),

    (["fee problem", "payment issue", "finance complaint", "accounts"],
     "Use **Fee / Finance** category → **Finance Office** / **Accounts Department** handle it."),

    (["medical", "health", "doctor", "sick", "clinic"],
     "Submit under **Medical / Health** → **Medical Center** / **Campus Doctor**. For emergencies, visit directly."),

    (["harassment", "ragging", "bullying", "posh", "misconduct"],
     "Submit under **Harassment / Conduct** → **Grievance Cell**, **Dean of Students**, **POSH Committee**. Fully confidential."),

    (["transport", "bus complaint", "shuttle", "vehicle"],
     "Use **Transport** category → **Transport Office** / **Fleet Manager**. Mention route and time."),

    (["sports", "ground", "gym", "sports complex"],
     "Use **Sports / Facilities** → **Sports Department** / **Facilities Manager**."),

    (["admin complaint", "principal", "registrar"],
     "Use **Administration** category → **Admin Office** / **Principal Office** / **Registrar**."),

    (["how many grievances", "total grievances", "stats", "pending count",
      "statistics", "dashboard"],
     None),  # filled dynamically

    (["hello", "hi", "hey", "good morning", "help me", "what can you do"],
     "Hi! 👋 I'm **CampusAI Assistant**. I can help with:\n• **Grievances** — submit, track, escalation\n• **Lost & Found** — report, AI matching, anonymous chat\n• **Campus info** — departments, locations, policies\n\nWhat do you need?"),

    (["thank you", "thanks", "great", "helpful"],
     "You're welcome! 😊 Let me know if you need anything else."),

    (["bye", "goodbye", "see you"],
     "Goodbye! 👋 Come back anytime."),
]

def _local_chatbot(question, pending, resolved, escalated, lost, found, claimed):
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        import re

        def _clean(t):
            return re.sub(r'[^\w\s]', ' ', (t or '').lower()).strip()

        q_clean      = _clean(question)
        all_examples = []
        pair_index   = []

        for i, (examples, _) in enumerate(_QA_PAIRS):
            for ex in examples:
                all_examples.append(_clean(ex))
                pair_index.append(i)

        vec  = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        mat  = vec.fit_transform(all_examples + [q_clean])
        sims = cosine_similarity(mat[-1], mat[:-1])[0]

        best_ex_idx = int(sims.argmax())
        best_score  = float(sims[best_ex_idx])
        qa_idx      = pair_index[best_ex_idx]
        answer      = _QA_PAIRS[qa_idx][1]

        # Dynamic stats answer
        if answer is None:
            answer = (
                f"**Live campus stats right now:**\n"
                f"• Grievances — {pending} pending, {resolved} resolved, {escalated} escalated\n"
                f"• Lost & Found — {lost} lost reports open, {found} found items waiting, {claimed} matched"
            )

        if best_score >= 0.12:
            return jsonify({'ok': True, 'reply': answer, 'engine': 'local'})

    except Exception as e:
        print(f'[chatbot] local engine error: {e}')

    return jsonify({'ok': True, 'reply': (
        "I'm not sure about that. Try asking:\n"
        "• *How do I submit a grievance?*\n"
        "• *How does AI matching work?*\n"
        "• *How many pending grievances are there?*"
    ), 'engine': 'fallback'})