import gradio as gr
from pathlib import Path

CONTENT_DIR = Path(__file__).parent.parent / "content"

def _load_slides():
    text = (CONTENT_DIR / "slides_intro.md").read_text(encoding="utf-8")
    return [s.strip() for s in text.split("---") if s.strip()]

SLIDES = _load_slides()

SLIDE_CSS = """
<style>
.slide-container {
    min-height: 400px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    padding: 2em;
    font-size: 1.15em;
    line-height: 1.7;
}
.slide-container h1 { font-size: 2em; text-align: center; }
.slide-container h2 { font-size: 1.6em; text-align: center; margin-bottom: 0.8em; }
.slide-container h3 { font-size: 1.25em; }
.slide-container table { margin: 1em auto; }
.slide-progress { text-align: center; color: #888; font-size: 0.95em; margin-top: 0.5em; }
</style>
"""


def _go_prev(idx):
    new_idx = max(0, idx - 1)
    return new_idx, SLIDES[new_idx], f"Slide {new_idx + 1} / {len(SLIDES)}"


def _go_next(idx):
    new_idx = min(len(SLIDES) - 1, idx + 1)
    return new_idx, SLIDES[new_idx], f"Slide {new_idx + 1} / {len(SLIDES)}"


def build():
    gr.HTML(SLIDE_CSS)
    slide_index = gr.State(value=0)

    slide_content = gr.Markdown(
        value=SLIDES[0],
        elem_classes=["slide-container"],
    )

    with gr.Row():
        prev_btn = gr.Button("< Précédent", scale=1)
        next_btn = gr.Button("Suivant >", scale=1, variant="primary")

    progress = gr.Markdown(
        value=f"Slide 1 / {len(SLIDES)}",
        elem_classes=["slide-progress"],
    )

    prev_btn.click(
        fn=_go_prev,
        inputs=[slide_index],
        outputs=[slide_index, slide_content, progress],
    )
    next_btn.click(
        fn=_go_next,
        inputs=[slide_index],
        outputs=[slide_index, slide_content, progress],
    )
