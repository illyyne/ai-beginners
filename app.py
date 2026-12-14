import gradio as gr
from tabs import quiz, demo_ml, demo_explainer

APP_CSS = """
.quiz-question { font-size: 1.3em !important; }
.gradio-container { max-width: 1400px !important; margin: auto; }
"""

with gr.Blocks(title="IA pour Débutants") as app:
    gr.HTML("""
    <div style="text-align: center; padding: 20px 16px; margin-bottom: 16px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                border-radius: 16px; color: white;
                box-shadow: 0 8px 30px rgba(102, 126, 234, 0.3);">
      <h1 style="margin: 0; color: white; font-size: 2em;">L'Intelligence Artificielle pour les Debutants</h1>
      <p style="margin: 8px 0 0; opacity: 0.9; font-size: 1.1em;">
        Explorez le Machine Learning et les reseaux de neurones de maniere interactive
      </p>
    </div>
    """)
    with gr.Tabs():
        with gr.Tab("Quiz"):
            quiz.build()
        with gr.Tab("Modeliser"):
            demo_ml.build()
        with gr.Tab("AI Explainer"):
            demo_explainer.build()

if __name__ == "__main__":
    app.launch(theme=gr.themes.Soft(), css=APP_CSS)
