---
title: Bangla English Documentary Voiceover Studio
emoji: 🎙️
colorFrom: slate
colorTo: amber
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
python_version: "3.10"
startup_duration_timeout: 30m
short_description: Bangla and English documentary voiceover studio
pinned: false
---

# Bangla + English Documentary Voiceover Studio

A Gradio studio for long-form Bengali and English narration with voice-reference conditioning, inline emotion tags, automatic language detection, pause insertion, and WAV/MP3 export.

## Current architecture

- English narration: ResembleAI Chatterbox.
- Bengali narration: BosonLab Chatterbox Bangla, loaded through the Chatterbox fine-tuning toolkit.
- Four user-provided reference samples: normal (required), sad, excited, serious (optional).
- Tags: [normal], [sad], [excited], [serious], [pause=1.0s], [bn], [en].
- Bengali Unicode auto-detection when language mode is Auto-detect.
- Long text is split into chunks of at most 220 characters before synthesis.
- WAV and MP3 output; reference files are not intentionally persisted by application code.

## Deployment

This repository has two deployment paths:

1. Hugging Face Spaces (Gradio + ZeroGPU when available).
2. GitHub Pages control portal with a Google Colab fallback notebook.

The GitHub Actions deploy workflow creates a public Gradio Space on ZeroGPU automatically (if your Hugging Face account is eligible) and uploads the app. Add these GitHub Actions repository secrets:

- `HF_TOKEN`: a Hugging Face write token authorized to upload files to the Space.
- `HF_SPACE_ID`: exact Space ID, for example `your-hf-username/bangla-english-doc-voice-studio`.

The workflow creates the Space if needed, requests ZeroGPU, and uploads the application files whenever code is pushed to main. The Hugging Face account must be eligible for ZeroGPU. GitHub Pages is deployed from the `docs/` directory by the Pages workflow; enable Pages with GitHub Actions as the build source in repository Settings if GitHub has not enabled it automatically.

## Free-tier reality

This project does not promise unlimited or always-available free GPU. Hugging Face ZeroGPU access, account eligibility, daily quota, queueing, model download time, and hardware allocation are governed by Hugging Face. Google Colab free GPU access is also discretionary and may disconnect or deny GPU access. A free live service is therefore best-effort, not guaranteed uptime.

GitHub Pages hosts only the static portal. It cannot run PyTorch inference.

## Model and commercial-use review

The upstream Chatterbox code repository and the two Bengali model cards currently declare MIT licensing. The fine-tuning toolkit declares Apache-2.0. See the linked model cards and licenses below. This is a preliminary repository-metadata check, not a legal opinion or a guarantee that all training-data rights, voice rights, or platform monetization rules are satisfied.

- English base model: https://github.com/resemble-ai/chatterbox
- Bengali model: https://huggingface.co/BosonLab/chatterbox-bangla
- Optional Bangladeshi model: https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-chatterbox-888k
- Bengali inference toolkit: https://github.com/gokhaneraslan/chatterbox-finetuning

The app currently uses BosonLab as the Bengali engine. EMTIAZZ is documented as an optional model candidate but is not yet wired into the runtime adapter. Do not select or distribute an alternate checkpoint until its loader and output have been validated.

Use only your own voice or a voice for which you have explicit permission. A model's MIT license does not grant rights to imitate another person's voice, clear dataset rights, or guarantee YouTube monetization approval. Review the upstream model card, dataset provenance, and current platform policies before commercial publication.

## Voice sample tips

- Record in a quiet room, with one speaker and no music.
- Keep microphone distance and room conditions similar across all four samples.
- Use clean 5–15 second clips (3–30 seconds accepted by the app).
- Speak naturally; do not add background music or heavy effects.
- The optional emotion samples fall back to the normal sample when missing.

## Emotion and language tags

Emotion tags stay active until another emotion tag is used. Language tags stay active until another language tag is used. Auto-detect checks Bengali Unicode characters.

Example:

```text
[normal] This is the opening narration.
[pause=1.0s]
[serious] The situation was about to change.
[bn] কিন্তু ইতিহাস অন্য এক পরিণতির অপেক্ষায় ছিল।
[sad] The cost of the campaign would be remembered for generations.
```

## Known limitations

- Chatterbox is an archived research project and is no longer maintained by Resemble AI; pin and review dependency versions before production.
- Bengali model quality is best on clearly punctuated Bengali text. It is optimized for Bengali, not general English.
- Emotion tags combine reference-sample selection with Chatterbox generation controls. They do not guarantee a precise human acting performance.
- Chunk boundaries may create audible transitions in very long narration.
- This initial implementation has not yet passed a full live ZeroGPU/Colab audio-quality test. Treat deployment and output as NOT VERIFIED until tested with real samples.

## Privacy

Reference recordings are passed to the inference process for the current generation. The app code does not write them into the repository or a persistent application database. Hosting providers may process temporary files and service logs under their own policies. Do not upload sensitive recordings.

## License

Project code: MIT. Third-party model weights, libraries, and datasets remain under their respective licenses.
