# Hugging Face Image Generator

This project provides a simple Gradio app that generates images from prompts using a Hugging Face model via the Inference API.

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Set your Hugging Face token:

```bash
export HF_TOKEN="your_token_here"
```

## Run

```bash
python app.py
```

Then open the printed URL in your browser.

## Notes

- The default model is `stabilityai/stable-diffusion-2-1`.
- You can change the model ID directly in the UI.
