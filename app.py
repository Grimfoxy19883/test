import os
from io import BytesIO

import gradio as gr
from huggingface_hub import InferenceClient
from PIL import Image

DEFAULT_MODEL = "stabilityai/stable-diffusion-2-1"


def generate_image(
    prompt: str,
    negative_prompt: str,
    model_id: str,
    num_inference_steps: int,
    guidance_scale: float,
    seed: int,
):
    token = os.getenv("HF_TOKEN")
    if not token:
        raise gr.Error("HF_TOKEN is not set. Add your Hugging Face token to the environment.")

    client = InferenceClient(model=model_id, token=token)
    image_bytes = client.text_to_image(
        prompt=prompt,
        negative_prompt=negative_prompt or None,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        seed=seed,
    )
    image = Image.open(BytesIO(image_bytes))
    return image


def build_demo():
    with gr.Blocks(title="Hugging Face Image Generator") as demo:
        gr.Markdown(
            """
            # Hugging Face Image Generator
            Generate images from prompts using a Hugging Face model.
            """
        )
        with gr.Row():
            with gr.Column(scale=2):
                prompt = gr.Textbox(
                    label="Prompt",
                    placeholder="A futuristic city skyline at sunset",
                    lines=3,
                )
                negative_prompt = gr.Textbox(
                    label="Negative Prompt",
                    placeholder="low quality, blurry",
                    lines=2,
                )
                model_id = gr.Textbox(
                    label="Model ID",
                    value=DEFAULT_MODEL,
                )
                num_inference_steps = gr.Slider(
                    1,
                    80,
                    value=30,
                    step=1,
                    label="Inference Steps",
                )
                guidance_scale = gr.Slider(
                    1.0,
                    20.0,
                    value=7.5,
                    step=0.5,
                    label="Guidance Scale",
                )
                seed = gr.Number(
                    label="Seed",
                    value=42,
                    precision=0,
                )
                submit = gr.Button("Generate")
            with gr.Column(scale=3):
                output = gr.Image(label="Generated Image")

        submit.click(
            fn=generate_image,
            inputs=[
                prompt,
                negative_prompt,
                model_id,
                num_inference_steps,
                guidance_scale,
                seed,
            ],
            outputs=output,
        )

    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.launch()
