import os
import sys
import gradio as gr
import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ─── Pre-load models at startup ──────────────────────────────────────────────
print("=" * 60)
print("  GlaucomaAI Clinical Suite  |  Loading models...")
print("=" * 60)

from inference.predict import GlaucomaPredictor
_predictor = GlaucomaPredictor(config_path="configs/config.yaml")

from inference.rag_assistant import GlaucomaRAGAssistant
_rag = GlaucomaRAGAssistant()
_rag.build_knowledge_base()
print("  All systems ready! → http://localhost:7860")
print("=" * 60)


# ─── Prediction ───────────────────────────────────────────────────────────────
def run_prediction(image):
    if image is None:
        return None, "—", "—", "—", "—", "—", "—", None
    try:
        tmp_path = "predictions/_gradio_tmp.jpg"
        os.makedirs("predictions", exist_ok=True)
        Image.fromarray(image).save(tmp_path)

        result = _predictor.predict(tmp_path, save_dir="predictions")
        vis_img = cv2.cvtColor(cv2.imread(result["visual_path"]), cv2.COLOR_BGR2RGB)

        diag = result["diagnosis"]
        prob = f"{result['glaucoma_probability'] * 100:.1f}%"
        b    = result["biomarkers"]
        vcdr = f"{b['vcdr']:.4f}"
        hcdr = f"{b['hcdr']:.4f}"
        isnt = "✅ Compliant" if b["isnt_compliance"] else "⚠️ Violated"
        cdr_area = f"{b['cup_disc_area_ratio']:.4f}"

        diag_label = f"{'⚠️ ' if diag == 'Glaucoma' else '✅ '}{diag}"

        return vis_img, vcdr, hcdr, cdr_area, isnt, diag_label, prob, result

    except Exception as e:
        import traceback
        traceback.print_exc()
        return None, "Error", "Error", "Error", "Error", str(e), "—", None


# ─── RAG ─────────────────────────────────────────────────────────────────────
def run_rag_query(pred_dict, question, history):
    if not question.strip():
        return history, ""
    try:
        print(f"\n[DEBUG RAG] Received State: {pred_dict}")
        if not pred_dict:
            pred_dict = {"diagnosis": "Unknown", "glaucoma_probability": 0.0, "biomarkers": {"vcdr": 0.0}}
            print(f"[DEBUG RAG] State was empty! Using default: {pred_dict}")

        answer = _rag.generate_explanation(prediction_dict=pred_dict, user_question=question)
        history = history or []
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})
        return history, ""
    except Exception as e:
        history = history or []
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": f"❌ Error: {e}"})
        return history, ""


# ─── CSS ─────────────────────────────────────────────────────────────────────
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
* { font-family: 'Inter', sans-serif !important; box-sizing: border-box; }

/* Gradio 6 Custom CSS Variables (Nukes all white backgrounds) */
:root, .dark {
    --background-fill-primary: #1a1c24 !important;
    --background-fill-secondary: #13151d !important;
    --border-color-primary: #333750 !important;
    --block-background-fill: #13151d !important;
    --block-border-color: #333750 !important;
    --panel-background-fill: #13151d !important;
    --panel-border-color: #333750 !important;
    --form-gap-width: 1px !important;
    --button-secondary-background-fill: #23263a !important;
    --button-primary-background-fill: #3b82f6 !important;
    --body-text-color: #e5e7eb !important;
    --color-text: #e5e7eb !important;
    --text-color: #e5e7eb !important;
}

/* Page background — dark charcoal matching reference UI */
body, .gradio-container, .main {
    background: #1a1c24 !important;
    color: #d1d5db !important;
    min-height: 100vh;
}
.gap, .contain { background: #1a1c24 !important; }

/* Top header strip */
.top-bar {
    background: #13151d;
    border-bottom: 1px solid #2a2d3a;
    padding: 14px 24px;
    display: flex; align-items: center; gap: 14px;
    margin-bottom: 0;
}
.top-bar-logo { font-size: 1.4em; }
.top-bar-title { font-size: 1.05em; font-weight: 600; color: #e5e7eb; }
.top-bar-sub   { font-size: 0.78em; color: #6b7280; margin-top: 1px; }
.top-bar-badges { margin-left: auto; display: flex; gap: 6px; }
.tbadge {
    background: #23263a; border: 1px solid #333750;
    color: #7c86b8; font-size: 0.7em; padding: 3px 9px; border-radius: 4px;
}

/* Tab bar */
.tabs > div[role="tablist"] {
    background: #13151d !important;
    border-bottom: 1px solid #2a2d3a !important;
    border-radius: 0 !important;
    padding: 0 16px !important;
    gap: 0 !important;
}
button[role="tab"] {
    border-radius: 0 !important; border: none !important;
    color: #6b7280 !important; font-size: 0.85em !important;
    font-weight: 500 !important; padding: 10px 18px !important;
    border-bottom: 2px solid transparent !important;
    margin-bottom: -1px !important;
    background: transparent !important;
    transition: all 0.2s !important;
}
button[role="tab"]:hover { color: #d1d5db !important; }
button[role="tab"][aria-selected="true"] {
    color: #60a5fa !important;
    border-bottom: 2px solid #3b82f6 !important;
    background: transparent !important;
}

/* Panel cards */
.panel {
    background: #20232e;
    border: 1px solid #2a2d3a;
    border-radius: 8px;
    padding: 0;
    overflow: hidden;
}
.panel-header {
    background: #191b25;
    border-bottom: 1px solid #2a2d3a;
    padding: 8px 14px;
    font-size: 0.78em;
    font-weight: 500;
    color: #9ca3af;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
.panel-body { padding: 14px; }

/* Result boxes — mimicking reference UI's info boxes */
.result-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-bottom: 10px;
}
.result-box {
    background: #191b25;
    border: 1px solid #2a2d3a;
    border-radius: 6px;
    padding: 12px 14px;
}
.result-label { font-size: 0.74em; color: #6b7280; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 6px; }
.result-value { font-size: 1.15em; font-weight: 600; color: #e5e7eb; }
.result-hint  { font-size: 0.72em; color: #4b5563; margin-top: 3px; }
.result-value.glaucoma { color: #f87171; }
.result-value.normal   { color: #34d399; }

/* Biomarker strip */
.bm-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin-top: 10px;
}
.bm-box {
    background: #191b25;
    border: 1px solid #2a2d3a;
    border-radius: 6px;
    padding: 9px 10px;
    text-align: center;
}
.bm-label { font-size: 0.68em; color: #6b7280; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 4px; }
.bm-val   { font-size: 0.95em; font-weight: 600; color: #d1d5db; }

/* Legend strip */
.legend-strip {
    display: flex; gap: 16px; align-items: center;
    font-size: 0.78em; color: #6b7280; padding: 7px 0;
}
.leg-dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; margin-right: 4px; }

/* Image components */
.img-upload .wrap { 
    border: 1px solid #2a2d3a !important;
    border-radius: 6px !important;
    background: #13151d !important;
}
.img-upload .wrap:hover {
    border-color: #3b82f6 !important;
}

/* Buttons */
.btn-submit button {
    background: #3b82f6 !important;
    border: none !important; color: white !important;
    font-weight: 600 !important; font-size: 0.92em !important;
    border-radius: 6px !important;
    padding: 10px 20px !important;
    transition: background 0.2s !important;
}
.btn-submit button:hover { background: #2563eb !important; }
.btn-ask button {
    background: #3b82f6 !important;
    border: none !important; color: white !important;
    font-weight: 600 !important; border-radius: 6px !important;
}

/* Chatbot */
.chat-wrap > div {
    background: #20232e !important;
    border: 1px solid #2a2d3a !important;
    border-radius: 8px !important;
}

/* Textbox */
textarea, input[type=text] {
    background: #191b25 !important;
    border: 1px solid #2a2d3a !important;
    border-radius: 6px !important;
    color: #e5e7eb !important;
}
textarea:focus, input[type=text]:focus {
    border-color: #3b82f6 !important;
    outline: none !important;
}

/* Fix Gradio's internal white backgrounds and dark text */
.dark .gradio-container { background: #1a1c24 !important; }
.dark .contain { background: #1a1c24 !important; border: none !important; }
.dark .form { background: #13151d !important; border: 1px solid #333750 !important; }
.dark .block { background: #13151d !important; border: 1px solid #333750 !important; }
.dark .box { background: #13151d !important; border: 1px solid #333750 !important; }

/* Force Chat text to be readable aggressively */
.dark .chat-wrap, .dark .chat-wrap * { color: #e5e7eb !important; }
.dark .prose, .dark .prose * { color: #e5e7eb !important; }
.dark .message-wrap, .dark .message-wrap * { color: #e5e7eb !important; }
.dark .message p { color: #e5e7eb !important; }
.dark .message { background: #191b25 !important; border: 1px solid #333750 !important; color: #e5e7eb !important; }
.dark .message.user { background: #23263a !important; color: #e5e7eb !important; }


/* Misc */
label { color: #9ca3af !important; font-size: 0.82em !important; }
.gr-button.secondary { background: #23263a !important; border: 1px solid #2a2d3a !important; color: #9ca3af !important; border-radius: 6px !important; }
"""

# Force Gradio into dark mode immediately
DARK_JS = """
function() { 
    document.documentElement.classList.add('dark'); 
}
"""

TOPBAR = """
<div class="top-bar">
    <span class="top-bar-logo">🔬</span>
    <div>
        <div class="top-bar-title">GlaucomaAI Clinical Suite</div>
        <div class="top-bar-sub">Multi-modal glaucoma screening with RAG clinical explanations</div>
    </div>
    <div class="top-bar-badges">
        <span class="tbadge">Transformer Segmenter</span>
        <span class="tbadge">EfficientNet-B3</span>
        <span class="tbadge">XGBoost</span>
        <span class="tbadge">Pinecone + Gemini RAG</span>
    </div>
</div>
"""

SAMPLE_QS = [
    "What does this VCDR value indicate?",
    "Why is this patient classified as Glaucoma?",
    "What treatment options are available?",
    "Explain the ISNT rule violation.",
    "Is this early or advanced glaucoma?",
    "What follow-up schedule is recommended?",
]


with gr.Blocks(title="GlaucomaAI Clinical Suite") as app:

    gr.HTML(TOPBAR)

    pred_state = gr.State(None)

    with gr.Tabs():

        # ── Tab 1: AI Prediction ─────────────────────────────────────────────
        with gr.TabItem("  🔍  AI Prediction  "):
            gr.HTML('<div style="height:12px"></div>')

            with gr.Row(equal_height=False):

                # ── Left: Upload ────────────────────────────────────────────
                with gr.Column(scale=4):
                    gr.HTML('<div class="panel-header" style="border-radius:8px 8px 0 0; background:#191b25; border:1px solid #2a2d3a; padding:8px 14px; font-size:0.78em; font-weight:500; color:#9ca3af; text-transform:uppercase; letter-spacing:0.06em;">Upload Your Retinal Fundus Image</div>')
                    image_in = gr.Image(
                        label="", type="numpy",
                        elem_classes=["img-upload"],
                        height=400,
                        show_label=False,
                    )
                    submit_btn = gr.Button("  Submit Analysis  ", elem_classes=["btn-submit"], size="lg")

                # ── Right: Results + Visualization ─────────────────────────
                with gr.Column(scale=5):

                    # Result boxes (VCDR + Diagnosis side by side)
                    with gr.Row():
                        with gr.Column(scale=1):
                            gr.HTML('<div class="panel-header" style="border-radius:8px 8px 0 0; background:#191b25; border:1px solid #2a2d3a; border-bottom:none; padding:8px 14px; font-size:0.78em; font-weight:500; color:#9ca3af; text-transform:uppercase; letter-spacing:0.06em;">Vertical Cup to Disc Ratio</div>')
                            vcdr_out = gr.Textbox(
                                label="", value="—",
                                interactive=False,
                                elem_id="vcdr_box",
                            )
                        with gr.Column(scale=1):
                            gr.HTML('<div class="panel-header" style="border-radius:8px 8px 0 0; background:#191b25; border:1px solid #2a2d3a; border-bottom:none; padding:8px 14px; font-size:0.78em; font-weight:500; color:#9ca3af; text-transform:uppercase; letter-spacing:0.06em;">Predicted Diagnosis (>0.6 is suspicious)</div>')
                            diag_out = gr.Textbox(
                                label="", value="—",
                                interactive=False,
                            )

                    # Secondary metrics
                    with gr.Row():
                        hcdr_out    = gr.Textbox(label="HCDR",           value="—", interactive=False, scale=1)
                        cdrarea_out = gr.Textbox(label="Cup/Disc Area",  value="—", interactive=False, scale=1)
                        isnt_out    = gr.Textbox(label="ISNT Rule",      value="—", interactive=False, scale=1)
                        prob_out    = gr.Textbox(label="Glaucoma Prob.", value="—", interactive=False, scale=1)

                    # Visualization
                    gr.HTML("""
                    <div class="panel-header" style="border-radius:8px 8px 0 0; background:#191b25; border:1px solid #2a2d3a; border-bottom:none; padding:8px 14px; font-size:0.78em; font-weight:500; color:#9ca3af; text-transform:uppercase; letter-spacing:0.06em; margin-top:8px;">
                        Detected Disc and Cup
                    </div>
                    <div class="legend-strip" style="padding:6px 14px; background:#191b25; border:1px solid #2a2d3a; border-top:none; border-bottom:none;">
                        <span><span class="leg-dot" style="background:#22c55e"></span>Green = Optic Disc</span>
                        <span><span class="leg-dot" style="background:#3b82f6"></span>Blue = Optic Cup</span>
                    </div>
                    """)
                    vis_out = gr.Image(
                        label="", type="numpy",
                        height=280, interactive=False,
                        show_label=False,
                    )

            submit_btn.click(
                fn=run_prediction,
                inputs=[image_in],
                outputs=[vis_out, vcdr_out, hcdr_out, cdrarea_out, isnt_out, diag_out, prob_out, pred_state],
            )

        # ── Tab 2: RAG Clinical Assistant ────────────────────────────────────
        with gr.TabItem("  💬  Clinical Assistant (RAG)  "):
            gr.HTML('<div style="height:12px"></div>')

            with gr.Row(equal_height=False):

                # Left – optional patient image + sample questions
                with gr.Column(scale=1, min_width=260):
                    gr.HTML('<div class="panel-header" style="border-radius:8px 8px 0 0; background:#191b25; border:1px solid #2a2d3a; padding:8px 14px; font-size:0.78em; font-weight:500; color:#9ca3af; text-transform:uppercase; letter-spacing:0.06em;">Patient Image (optional)</div>')
                    rag_image = gr.Image(
                        label="", type="numpy",
                        elem_classes=["img-upload"],
                        height=200, show_label=False,
                        interactive=False,
                    )
                    
                    # Sync the main tab image into the RAG tab automatically
                    image_in.change(fn=lambda x: x, inputs=[image_in], outputs=[rag_image])
                    gr.HTML('<br/><div style="font-size:0.78em; font-weight:600; color:#6b7280; text-transform:uppercase; letter-spacing:0.06em; margin-bottom:8px;">Example Questions</div>')
                    for q in SAMPLE_QS:
                        gr.HTML(f'<div style="color:#6b7280; font-size:0.82em; padding:6px 0; border-bottom:1px solid #23263a;">▸ {q}</div>')

                # Right – chatbot
                with gr.Column(scale=2):
                    gr.HTML('<div class="panel-header" style="border-radius:8px 8px 0 0; background:#191b25; border:1px solid #2a2d3a; padding:8px 14px; font-size:0.78em; font-weight:500; color:#9ca3af; text-transform:uppercase; letter-spacing:0.06em;">Gemini Clinical AI Assistant (Powered by Pinecone RAG)</div>')
                    chatbot = gr.Chatbot(
                        label="", height=420,
                        elem_classes=["chat-wrap"],
                        show_label=False,
                        buttons=["copy"],
                        avatar_images=(None, None),
                        layout="bubble",
                    )
                    with gr.Row():
                        question_in = gr.Textbox(
                            label="", scale=5, lines=1,
                            placeholder="Ask a clinical question about this patient…",
                            show_label=False,
                        )
                        ask_btn = gr.Button("Ask ➤", scale=1, elem_classes=["btn-ask"])
                    clear_btn = gr.Button("🗑️  Clear Chat", size="sm", variant="secondary")

            ask_btn.click(
                fn=run_rag_query,
                inputs=[pred_state, question_in, chatbot],
                outputs=[chatbot, question_in],
            )
            question_in.submit(
                fn=run_rag_query,
                inputs=[pred_state, question_in, chatbot],
                outputs=[chatbot, question_in],
            )
            clear_btn.click(lambda: None, outputs=[chatbot])


if __name__ == "__main__":
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        inbrowser=True,
        css=CSS,
        js=DARK_JS,
        theme=gr.themes.Monochrome(),
    )
