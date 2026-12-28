"""Gradio bilingual documentary voiceover studio."""
import os

# Import ZeroGPU before Gradio, torch, or any model modules.
try:
    import spaces
except ImportError:
    spaces = None

import gradio as gr
from engine import synthesize_documentary

GPU = spaces.GPU(duration=120) if spaces is not None and not os.getenv("STUDIO_COLAB") else (lambda fn: fn)

@GPU
def generate(script, normal, sad, excited, serious, language, exaggeration, cfg, progress=gr.Progress()):
    try:
        if not normal: raise gr.Error("Normal / Documentary voice sample is required.")
        wav,mp3 = synthesize_documentary(script,normal,sad,excited,serious,language,exaggeration,cfg,progress)
        return wav,mp3,"সম্পন্ন! Your documentary voiceover is ready."
    except gr.Error: raise
    except Exception as exc: raise gr.Error(f"Voiceover could not be generated: {exc}") from exc

def insert_tag(current, token): return (current or "") + token

with gr.Blocks(theme=gr.themes.Soft(primary_hue="amber",secondary_hue="slate",neutral_hue="slate"),
               title="Bilingual Documentary Voiceover Studio",
               css=".gradio-container{max-width:1180px!important;background:#0b1220!important}.hero{padding:22px;border:1px solid #334155;border-radius:18px;background:linear-gradient(135deg,#172033,#101827)}.hero h1{color:#f8fafc}.hero p{color:#cbd5e1}") as demo:
    gr.HTML('<div class="hero"><h1>🎙️ Documentary Voiceover Studio</h1><p>বাংলা + English • Voice reference cloning • Emotion tags • Long-form narration</p><p>Upload only voices you own or have permission to use.</p></div>')
    with gr.Row():
        language=gr.Dropdown(["Auto-detect","বাংলা","English"],value="Auto-detect",label="Script language / ভাষা")
        exaggeration=gr.Slider(0,1,value=.5,step=.05,label="Expression strength")
        cfg=gr.Slider(0,1,value=.5,step=.05,label="Voice guidance (CFG)")
    gr.Markdown("### 1. Voice samples / নিজের কণ্ঠের নমুনা\nপরিষ্কার, একক কণ্ঠের ৫–১৫ সেকেন্ডের WAV বা MP3 দিন।")
    with gr.Row():
        normal=gr.Audio(label="Normal / Documentary (Required)",type="filepath",sources=["upload"])
        sad=gr.Audio(label="Sad / Emotional (Optional)",type="filepath",sources=["upload"])
    with gr.Row():
        excited=gr.Audio(label="Excited / Dramatic (Optional)",type="filepath",sources=["upload"])
        serious=gr.Audio(label="Serious / Intense (Optional)",type="filepath",sources=["upload"])
    gr.Markdown("### 2. Documentary script / স্ক্রিপ্ট")
    script=gr.Textbox(label="Paste your complete script here",placeholder="একটি গভীর documentary narration লিখুন...\n[serious] The fate of the campaign was about to change.\n[sad] হাজারো মানুষের জীবনে নেমে এসেছিল অন্ধকার।",lines=14)
    with gr.Row():
        for label,token in [("+ [normal]","[normal] "),("+ [sad]","[sad] "),("+ [excited]","[excited] "),("+ [serious]","[serious] "),("+ [pause=1.0s]","[pause=1.0s] "),("+ [bn]","[bn] "),("+ [en]","[en] ")]:
            gr.Button(label,size="sm").click(insert_tag,[script,gr.State(token)],script)
    gr.Markdown("Emotion tags remain active until changed. Language tags remain active until changed; Auto-detect checks Bengali Unicode.")
    run=gr.Button("✨ Generate Full Voiceover",variant="primary",size="lg")
    status=gr.Markdown("Ready when you are.")
    with gr.Row():
        wav_out=gr.Audio(label="Preview — WAV",type="filepath")
        mp3_out=gr.File(label="Download — MP3")
    run.click(generate,[script,normal,sad,excited,serious,language,exaggeration,cfg],[wav_out,mp3_out,status])
    gr.Markdown("---\nFree-tier quotas, GPU availability, model download time and runtime limits depend on Hugging Face / Google Colab. Review model and dataset licenses before commercial use. AI-generated audio does not guarantee YouTube monetization approval.")

if __name__=="__main__":
    demo.queue(max_size=4).launch(server_name="0.0.0.0",server_port=int(os.getenv("PORT","7860")),mcp_server=True)
