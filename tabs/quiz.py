import json
import gradio as gr
from pathlib import Path

CONTENT_DIR = Path(__file__).parent.parent / "content"


def _load_questions():
    with open(CONTENT_DIR / "quiz_questions.json", encoding="utf-8") as f:
        return json.load(f)


QUESTIONS = _load_questions()
N = len(QUESTIONS)

ICON_MAP = {
    "brain": "\U0001f9e0", "calendar": "\U0001f4c5", "cat": "\U0001f431",
    "math": "\U0001f9ee", "balance": "⚖️", "data": "\U0001f4ca",
    "calculator": "\U0001f5a9", "cat2": "\U0001f63a", "art": "\U0001f3a8",
    "medical": "\U0001f3e5", "chat": "\U0001f4ac", "car": "\U0001f697",
}


def _progress_dots(idx, total):
    dots = ""
    for i in range(total):
        if i < idx:
            dots += '<span style="display:inline-block;width:14px;height:14px;border-radius:50%;background:#10b981;margin:0 3px;"></span>'
        elif i == idx:
            dots += '<span style="display:inline-block;width:14px;height:14px;border-radius:50%;background:#667eea;margin:0 3px;border:2px solid #4f46e5;"></span>'
        else:
            dots += '<span style="display:inline-block;width:14px;height:14px;border-radius:50%;background:#e5e7eb;margin:0 3px;"></span>'
    return f'<div style="text-align:center;margin:8px 0;">{dots}</div>'


def _question_html(idx):
    q = QUESTIONS[idx]
    icon = ICON_MAP.get(q.get("icon", ""), "❓")
    myth = q.get("myth", "")
    myth_badge = ""
    if myth:
        myth_badge = (
            f'<div style="display:inline-block;padding:4px 14px;border-radius:20px;'
            f'background:#fef3c7;color:#92400e;font-size:0.85em;font-weight:600;margin-bottom:8px;">'
            f'Mythe populaire : &laquo; {myth} &raquo;</div><br>'
        )

    return f"""
    <div style="border:2px solid #e5e7eb;border-radius:16px;padding:24px;
                background:linear-gradient(135deg,#f8fafc,white);margin-bottom:12px;">
      {_progress_dots(idx, N)}
      <div style="text-align:center;font-size:2.5em;margin:8px 0;">{icon}</div>
      {myth_badge}
      <div style="text-align:center;color:#6b7280;font-weight:600;font-size:0.9em;margin-bottom:4px;">
        Question {idx + 1} sur {N}
      </div>
      <div style="text-align:center;font-size:1.3em;font-weight:bold;color:#1f2937;line-height:1.4;">
        {q['question']}
      </div>
    </div>
    """


def _score_html(score, answered_count, streak):
    streak_part = ""
    if streak >= 5:
        streak_part = f'<span style="margin-left:12px;color:#ef4444;font-weight:bold;">{streak} d\'affilee !!!</span>'
    elif streak >= 3:
        streak_part = f'<span style="margin-left:12px;color:#f59e0b;font-weight:bold;">{streak} d\'affilee !</span>'

    if answered_count == 0:
        pct_color = "#6b7280"
        pct = 0
    else:
        pct = int(100 * score / answered_count)
        pct_color = "#10b981" if pct >= 70 else "#f59e0b" if pct >= 40 else "#ef4444"

    return f"""
    <div style="display:flex;justify-content:center;gap:20px;flex-wrap:wrap;margin:8px 0;">
      <div style="padding:8px 20px;border-radius:12px;background:#f0fdf4;border:1px solid #86efac;">
        <strong style="color:#059669;">{score}</strong><span style="color:#6b7280;"> / {answered_count}</span>
        {streak_part}
      </div>
      <div style="padding:8px 20px;border-radius:12px;background:#f0f9ff;border:1px solid #93c5fd;">
        <strong style="color:{pct_color};">{pct}%</strong>
      </div>
    </div>
    """


def _submit(choice, q_idx, score, streak, answered_count):
    if choice is None:
        feedback = """
        <div style="padding:12px;border-radius:10px;background:#fffbeb;border:1px solid #fcd34d;text-align:center;">
          Choisis une reponse avant de valider !
        </div>
        """
        return (
            score, streak, answered_count,
            feedback,
            _score_html(score, answered_count, streak),
            gr.update(interactive=False),
            gr.update(visible=True),
        )

    q = QUESTIONS[q_idx]
    correct_answer = q["choices"][q["answer"]]
    is_correct = choice == correct_answer
    new_answered = answered_count + 1

    if is_correct:
        new_score = score + 1
        new_streak = streak + 1
        messages = ["Bravo !", "Excellent !", "Bien vu !", "Tu n'es pas tombe(e) dans le piege !", "Impressionnant !"]
        msg = messages[new_streak % len(messages)]
        feedback = f"""
        <div style="padding:16px;border-radius:12px;background:linear-gradient(135deg,#d1fae5,#ecfdf5);
                    border:2px solid #10b981;margin:8px 0;">
          <div style="text-align:center;font-size:1.5em;margin-bottom:8px;">&#10004; {msg}</div>
          <div style="color:#065f46;line-height:1.5;">{q['explanation']}</div>
        </div>
        """
    else:
        new_score = score
        new_streak = 0
        encouragements = [
            "C'est un mythe repandu, pas de honte !",
            "Beaucoup de gens pensent ca !",
            "C'est justement pour ca qu'on est la aujourd'hui !",
            "Tu n'es pas le/la seul(e) a croire ca !",
        ]
        enc = encouragements[q_idx % len(encouragements)]
        feedback = f"""
        <div style="padding:16px;border-radius:12px;background:linear-gradient(135deg,#fee2e2,#fff1f2);
                    border:2px solid #ef4444;margin:8px 0;">
          <div style="text-align:center;font-size:1.5em;margin-bottom:4px;">&#10008; {enc}</div>
          <div style="margin:8px 0;padding:8px 12px;border-radius:8px;background:white;border:1px solid #fca5a5;">
            La bonne reponse etait : <strong>{correct_answer}</strong>
          </div>
          <div style="color:#991b1b;line-height:1.5;margin-top:8px;">{q['explanation']}</div>
        </div>
        """

    return (
        new_score, new_streak, new_answered,
        feedback,
        _score_html(new_score, new_answered, new_streak),
        gr.update(interactive=False),
        gr.update(visible=True),
    )


def _next_question(q_idx, score, streak, answered_count):
    new_idx = q_idx + 1
    if new_idx >= N:
        pct = int(100 * score / N)
        if pct >= 80:
            emoji = "\U0001f929"
            rating = "Wow ! Tu ne te laisses pas berner par les mythes !"
            color = "#10b981"
        elif pct >= 60:
            emoji = "\U0001f60e"
            rating = "Pas mal ! Tu as deja un bon sens critique sur l'IA !"
            color = "#3b82f6"
        elif pct >= 40:
            emoji = "\U0001f914"
            rating = "Quelques mythes t'ont piege(e), mais c'est normal !"
            color = "#f59e0b"
        else:
            emoji = "\U0001f92f"
            rating = "L'IA est pleine de surprises ! Tu vas beaucoup apprendre aujourd'hui !"
            color = "#8b5cf6"

        final = f"""
        <div style="text-align:center;padding:30px;border-radius:20px;
                    background:linear-gradient(135deg,#667eea,#764ba2);color:white;margin:16px 0;">
          <div style="font-size:4em;margin-bottom:12px;">{emoji}</div>
          <div style="font-size:2em;font-weight:bold;margin-bottom:8px;">
            {score} / {N}
          </div>
          <div style="font-size:1.5em;opacity:0.95;margin-bottom:16px;">({pct}%)</div>
          <div style="font-size:1.2em;padding:12px 24px;border-radius:12px;
                      background:rgba(255,255,255,0.2);display:inline-block;">
            {rating}
          </div>
          <div style="margin-top:20px;font-size:0.95em;opacity:0.85;">
            Maintenant, passons a la pratique pour demystifier tout ca !
          </div>
        </div>
        """
        return (
            new_idx,
            final,
            gr.update(choices=[], value=None, visible=False),
            "",
            _score_html(score, N, streak),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=True),
        )

    return (
        new_idx,
        _question_html(new_idx),
        gr.update(choices=QUESTIONS[new_idx]["choices"], value=None, visible=True, interactive=True),
        "",
        _score_html(score, answered_count, streak),
        gr.update(visible=True),
        gr.update(visible=False),
        gr.update(visible=False),
    )


def _restart():
    return (
        0, 0, 0, 0,
        _question_html(0),
        gr.update(choices=QUESTIONS[0]["choices"], value=None, visible=True, interactive=True),
        "",
        _score_html(0, 0, 0),
        gr.update(visible=True),
        gr.update(visible=False),
        gr.update(visible=False),
    )


def build():
    gr.HTML("""
    <div style="text-align:center;padding:20px;border-radius:16px;margin-bottom:16px;
                background:linear-gradient(135deg,#fef3c7,#fde68a);border:2px solid #f59e0b;">
      <div style="font-size:2em;margin-bottom:8px;">&#129300;</div>
      <h2 style="margin:0 0 8px;color:#92400e;">Mythes ou Realites ?</h2>
      <p style="margin:0;color:#78350f;font-size:1.05em;">
        Testez vos connaissances (et vos idees recues !) sur l'Intelligence Artificielle.<br>
        Pas de panique, ce quiz est fait pour apprendre en s'amusant !
      </p>
    </div>
    """)

    q_idx = gr.State(value=0)
    score = gr.State(value=0)
    streak = gr.State(value=0)
    answered_count = gr.State(value=0)

    score_display = gr.HTML(value=_score_html(0, 0, 0))
    question_text = gr.HTML(value=_question_html(0))

    choices = gr.Radio(
        choices=QUESTIONS[0]["choices"],
        label="Ta reponse",
        interactive=True,
    )

    feedback = gr.HTML(value="")

    submit_btn = gr.Button("Valider", variant="primary", size="lg")
    next_btn = gr.Button("Question suivante  →", visible=False, size="lg")
    restart_btn = gr.Button("Recommencer le quiz", visible=False, variant="secondary", size="lg")

    submit_btn.click(
        fn=_submit,
        inputs=[choices, q_idx, score, streak, answered_count],
        outputs=[
            score, streak, answered_count,
            feedback, score_display,
            choices, next_btn,
        ],
    )

    next_btn.click(
        fn=_next_question,
        inputs=[q_idx, score, streak, answered_count],
        outputs=[
            q_idx,
            question_text, choices,
            feedback, score_display,
            submit_btn, next_btn, restart_btn,
        ],
    )

    restart_btn.click(
        fn=_restart,
        outputs=[
            q_idx, score, streak, answered_count,
            question_text, choices,
            feedback, score_display,
            submit_btn, next_btn, restart_btn,
        ],
    )
