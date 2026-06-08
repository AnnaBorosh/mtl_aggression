# =============================================================================
# Aggression Detection Demo
# Loads baseline (single-task) and MTL RoBERTa models
# =============================================================================

import torch
import torch.nn as nn
from transformers import RobertaTokenizer, RobertaModel
import gradio as gr

# ── CONFIG ────────────────────────────────────────────────────────────────────
DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN  = 128

AGGR_NAMES   = ["Неагресивний", "Помірно агресивний", "Високо агресивний"]
AGGR_COLORS  = ["#22c55e", "#f97316", "#ef4444"]   # green / orange / red
EKMAN_NAMES  = ["Гнів", "Відраза", "Страх", "Радість", "Смуток", "Здивування", "Нейтральний"]
EKMAN_EMOJIS = ["😠", "🤢", "😨", "😄", "😢", "😲", "😐"]

NUM_AGGR_LABELS    = 3
NUM_EMOTION_LABELS = 7


# ── MODELS ────────────────────────────────────────────────────────────────────
class SingleTaskModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder         = RobertaModel.from_pretrained("roberta-base")
        self.dropout         = nn.Dropout(0.1)
        self.aggression_head = nn.Linear(768, NUM_AGGR_LABELS)

    def forward(self, input_ids, attention_mask, task=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = self.dropout(out.last_hidden_state[:, 0, :])
        return self.aggression_head(cls)


class MTLModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder         = RobertaModel.from_pretrained("roberta-base")
        self.dropout         = nn.Dropout(0.1)
        self.aggression_head = nn.Linear(768, NUM_AGGR_LABELS)
        self.emotion_head    = nn.Linear(768, NUM_EMOTION_LABELS)

    def forward(self, input_ids, attention_mask, task):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = self.dropout(out.last_hidden_state[:, 0, :])
        if task == "aggression":
            return self.aggression_head(cls)
        elif task == "emotion":
            return self.emotion_head(cls)


# ── LOAD MODELS ───────────────────────────────────────────────────────────────
print("Loading tokenizer...")
tokenizer = RobertaTokenizer.from_pretrained("roberta-base")

print("Loading baseline model...")
baseline_model = SingleTaskModel().to(DEVICE)
baseline_model.load_state_dict(
    torch.load("baseline_roberta.pt", map_location=DEVICE)
)
baseline_model.eval()

print("Loading MTL model...")
mtl_model = MTLModel().to(DEVICE)
mtl_model.load_state_dict(
    torch.load("mtl_roberta.pt", map_location=DEVICE)
)
mtl_model.eval()

print(f"Models loaded on {DEVICE}.")


# ── INFERENCE ─────────────────────────────────────────────────────────────────
def predict(text: str):
    if not text or not text.strip():
        return build_empty_output()

    enc = tokenizer(
        text.strip(),
        truncation=True,
        padding="max_length",
        max_length=MAX_LEN,
        return_tensors="pt"
    )
    input_ids      = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)

    with torch.no_grad():
        # Baseline — aggression only
        bl_logits = baseline_model(input_ids, attention_mask)
        bl_probs  = torch.softmax(bl_logits, dim=-1)[0].cpu().numpy()
        bl_class  = int(bl_probs.argmax())
        bl_conf   = float(bl_probs[bl_class])

        # MTL — aggression
        mtl_ag_logits = mtl_model(input_ids, attention_mask, task="aggression")
        mtl_ag_probs  = torch.softmax(mtl_ag_logits, dim=-1)[0].cpu().numpy()
        mtl_ag_class  = int(mtl_ag_probs.argmax())
        mtl_ag_conf   = float(mtl_ag_probs[mtl_ag_class])

        # MTL — emotions
        mtl_em_logits = mtl_model(input_ids, attention_mask, task="emotion")
        mtl_em_probs  = torch.sigmoid(mtl_em_logits)[0].cpu().numpy()

    # Build baseline aggression HTML
    baseline_html = build_aggression_card(
        label=AGGR_NAMES[bl_class],
        confidence=bl_conf,
        all_probs=bl_probs,
        color=AGGR_COLORS[bl_class],
        model_name="Базова модель"
    )

    # Build MTL aggression + emotion HTML
    mtl_html = build_mtl_card(
        ag_label=AGGR_NAMES[mtl_ag_class],
        ag_conf=mtl_ag_conf,
        ag_probs=mtl_ag_probs,
        ag_color=AGGR_COLORS[mtl_ag_class],
        em_probs=mtl_em_probs
    )

    return baseline_html, mtl_html


def build_aggression_card(label, confidence, all_probs, color, model_name):
    bars = ""
    for i, (name, prob) in enumerate(zip(AGGR_NAMES, all_probs)):
        width = int(prob * 100)
        active = "font-weight:600;" if i == int(all_probs.argmax()) else "opacity:0.7;"
        bars += f"""
        <div style="margin-bottom:10px;">
            <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
                <span style="font-size:13px;{active}">{name}</span>
                <span style="font-size:13px;color:#94a3b8;">{prob*100:.1f}%</span>
            </div>
            <div style="background:#1e293b;border-radius:6px;height:8px;overflow:hidden;">
                <div style="width:{width}%;height:100%;background:{AGGR_COLORS[i]};
                            border-radius:6px;transition:width 0.5s ease;"></div>
            </div>
        </div>"""

    return f"""
    <div style="background:#0f172a;border:1px solid #1e293b;border-radius:16px;
                padding:24px;margin-bottom:16px;font-family:'DM Sans',sans-serif;">
        <div style="display:flex;align-items:center;gap:10px;margin-bottom:20px;">
            <div style="width:10px;height:10px;border-radius:50%;background:{color};
                        box-shadow:0 0 8px {color};"></div>
            <span style="font-size:12px;text-transform:uppercase;letter-spacing:2px;
                         color:#64748b;">{model_name}</span>
        </div>
        <div style="margin-bottom:20px;">
            <span style="font-size:28px;font-weight:700;color:{color};">{label}</span>
            <span style="font-size:14px;color:#64748b;margin-left:12px;">{confidence*100:.1f}% впевненість</span>
        </div>
        {bars}
    </div>"""


def build_mtl_card(ag_label, ag_conf, ag_probs, ag_color, em_probs):
    # Aggression bars
    ag_bars = ""
    for i, (name, prob) in enumerate(zip(AGGR_NAMES, ag_probs)):
        width = int(prob * 100)
        active = "font-weight:600;" if i == int(ag_probs.argmax()) else "opacity:0.7;"
        ag_bars += f"""
        <div style="margin-bottom:10px;">
            <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
                <span style="font-size:13px;{active}">{name}</span>
                <span style="font-size:13px;color:#94a3b8;">{prob*100:.1f}%</span>
            </div>
            <div style="background:#1e293b;border-radius:6px;height:8px;overflow:hidden;">
                <div style="width:{width}%;height:100%;background:{AGGR_COLORS[i]};
                            border-radius:6px;"></div>
            </div>
        </div>"""

    # Emotion pills — sorted by probability
    sorted_em = sorted(
        zip(EKMAN_NAMES, EKMAN_EMOJIS, em_probs),
        key=lambda x: x[2], reverse=True
    )

    em_pills = ""
    for name, emoji, prob in sorted_em:
        opacity = max(0.25, float(prob))
        intensity = int(prob * 100)
        em_pills += f"""
        <div style="display:flex;align-items:center;gap:8px;margin-bottom:10px;">
            <span style="font-size:18px;">{emoji}</span>
            <div style="flex:1;">
                <div style="display:flex;justify-content:space-between;margin-bottom:3px;">
                    <span style="font-size:12px;color:#cbd5e1;">{name}</span>
                    <span style="font-size:12px;color:#64748b;">{intensity}%</span>
                </div>
                <div style="background:#1e293b;border-radius:6px;height:6px;overflow:hidden;">
                    <div style="width:{intensity}%;height:100%;
                                background:linear-gradient(90deg,#6366f1,#a855f7);
                                border-radius:6px;opacity:{opacity};"></div>
                </div>
            </div>
        </div>"""

    return f"""
    <div style="background:#0f172a;border:1px solid #1e293b;border-radius:16px;
                padding:24px;font-family:'DM Sans',sans-serif;">
        <div style="display:flex;align-items:center;gap:10px;margin-bottom:20px;">
            <div style="width:10px;height:10px;border-radius:50%;background:{ag_color};
                        box-shadow:0 0 8px {ag_color};"></div>
            <span style="font-size:12px;text-transform:uppercase;letter-spacing:2px;
                         color:#64748b;">MTL Модель</span>
        </div>

        <div style="display:grid;grid-template-columns:1fr 1fr;gap:24px;">
            <div>
                <div style="margin-bottom:16px;">
                    <span style="font-size:28px;font-weight:700;color:{ag_color};">{ag_label}</span>
                    <span style="font-size:14px;color:#64748b;margin-left:12px;">{ag_conf*100:.1f}% впевненість</span>
                </div>
                <div style="font-size:11px;text-transform:uppercase;letter-spacing:1.5px;
                            color:#475569;margin-bottom:12px;">Рівень агресії</div>
                {ag_bars}
            </div>
            <div>
                <div style="font-size:11px;text-transform:uppercase;letter-spacing:1.5px;
                            color:#475569;margin-bottom:12px;">Емоційний профіль</div>
                {em_pills}
            </div>
        </div>
    </div>"""


def build_empty_output():
    empty = """<div style="background:#0f172a;border:1px dashed #1e293b;border-radius:16px;
                    padding:32px;text-align:center;color:#334155;font-family:'DM Sans',sans-serif;">
                    Введіть текст вище для аналізу
                </div>"""
    return empty, empty


# ── GRADIO UI ─────────────────────────────────────────────────────────────────
css = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,wght@0,300;0,400;0,500;0,600;0,700;1,400&family=DM+Mono:wght@400;500&display=swap');

:root {
    --bg:       #020817;
    --surface:  #0f172a;
    --border:   #1e293b;
    --text:     #e2e8f0;
    --muted:    #64748b;
    --accent:   #6366f1;
}

.gradio-container {
    max-width: 860px !important;
    margin: 0 auto !important;
    padding: 40px 24px !important;
    font-family: 'DM Sans', sans-serif !important;
    color: #e2e8f0 !important;
}

/* Title */
#app-title {
    text-align: center;
    margin-bottom: 8px;
}

#app-title h1 {
    font-size: 36px !important;
    font-weight: 700 !important;
    letter-spacing: -1px !important;
    background: linear-gradient(135deg, #e2e8f0 0%, #6366f1 100%);
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    background-clip: text !important;
    margin: 0 !important;
}

#app-desc {
    text-align: center;
    margin-bottom: 32px;
}

#app-desc p {
    color: var(--muted) !important;
    font-size: 15px !important;
    line-height: 1.6 !important;
    max-width: 600px;
    margin: 0 auto !important;
}

/* Input box */
#text-input textarea {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 15px !important;
    padding: 16px !important;
    resize: vertical !important;
    transition: border-color 0.2s !important;
}

#text-input textarea:focus {
    border-color: var(--accent) !important;
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,0.15) !important;
}

#text-input label span {
    color: var(--muted) !important;
    font-size: 12px !important;
    text-transform: uppercase !important;
    letter-spacing: 1.5px !important;
}

/* Analyse button */
#analyse-btn {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    border: none !important;
    border-radius: 10px !important;
    color: white !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    padding: 12px 32px !important;
    cursor: pointer !important;
    transition: opacity 0.2s, transform 0.1s !important;
    width: 100% !important;
    letter-spacing: 0.3px !important;
}

#analyse-btn:hover {
    opacity: 0.9 !important;
    transform: translateY(-1px) !important;
}

/* Output sections */
#baseline-out, #mtl-out {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
}

#baseline-out .prose, #mtl-out .prose {
    color: var(--text) !important;
}

/* Section labels */
.section-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: var(--muted);
    margin-bottom: 10px;
    margin-top: 24px;
}

/* Divider */
.divider {
    border: none;
    border-top: 1px solid var(--border);
    margin: 28px 0;
}

/* Hide gradio footer */
footer { display: none !important; }
.svelte-1ipelgc { display: none !important; }
"""

with gr.Blocks(css=css, title="Детектор агресії", theme=gr.themes.Base()) as demo:

    # Injecting <style> directly is more reliable than css= for full-page bg
    gr.HTML(f"""
        <style>
            html {{ background: #020817 !important; min-height: 100vh !important; }}
            body {{ background: #020817 !important; min-height: 100vh !important; }}
            .gradio-container {{ background: #020817 !important; min-height: 100vh !important; }}
            div.main {{ background: #020817 !important; }}
            footer {{ display: none !important; }}
        </style>
        <div id="app-title"><h1>Детектор агресії</h1></div>
        <div id="app-desc">
            <p>Аналізує текст соціальних мереж на рівень агресії та емоційний зміст.
            Порівнює стандартний однозадачний класифікатор з емоційно-обізнаною
            багатозадачною моделлю, навченою спільно на даних агресії та емоцій.</p>
        </div>
    """)

    text_input = gr.Textbox(
        placeholder="Вставте публікацію або коментар з соціальних мереж англійською мовою...",
        lines=4,
        label="Вхідний текст",
        elem_id="text-input"
    )

    analyse_btn = gr.Button("Аналізувати текст", elem_id="analyse-btn")

    gr.HTML('<hr class="divider"><div class="section-label">Базова модель — однозадачна RoBERTa</div>')
    baseline_out = gr.HTML(
        value="""<div style="background:#0f172a;border:1px dashed #1e293b;border-radius:16px;
                     padding:32px;text-align:center;color:#334155;font-family:'DM Sans',sans-serif;">
                     Результат з'явиться тут
                 </div>""",
        elem_id="baseline-out"
    )

    gr.HTML('<hr class="divider"><div class="section-label">MTL Модель — емоційно-обізнана RoBERTa</div>')
    mtl_out = gr.HTML(
        value="""<div style="background:#0f172a;border:1px dashed #1e293b;border-radius:16px;
                     padding:32px;text-align:center;color:#334155;font-family:'DM Sans',sans-serif;">
                     Результат з'явиться тут
                 </div>""",
        elem_id="mtl-out"
    )

    analyse_btn.click(
        fn=predict,
        inputs=[text_input],
        outputs=[baseline_out, mtl_out]
    )

    text_input.submit(
        fn=predict,
        inputs=[text_input],
        outputs=[baseline_out, mtl_out]
    )

if __name__ == "__main__":
    demo.launch(share=False)