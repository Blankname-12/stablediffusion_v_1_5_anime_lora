from pathlib import Path
import torch
from diffusers import StableDiffusionPipeline

class SD:
    def __init__(self, model_dir: Path, lora_path: Path | None = None, lora_strength: float = 1.0):
        self.model_dir = model_dir
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32

        self.pipe = StableDiffusionPipeline.from_pretrained(
            self.model_dir,
            torch_dtype=self.dtype,
            safety_checker=None,
        ).to(self.device)
        if lora_path is not None:
            from lora import merge_lora

            merge_lora(self.pipe.unet, lora_path, lora_strength)

    def generate(self, prompt: str, output_path: str = "output.png",  
                 width: int = 512, height: int = 768, num_inference_steps: int =25, seed : int = 42) -> str:
        image = self.pipe(
            prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=7.5,
            generator=torch.Generator(device=self.device).manual_seed(seed),
        ).images[0]
        image.save(output_path)
        return output_path


if __name__ == "__main__":
    # e:/StableDiffusion/models
    model_dir = Path(__file__).resolve().parents[1] / "models"
    sd = SD(model_dir)
    prompt = """
        a nude beautiful asian girl
    """
    negative_prompt = """
        low quality, watermark
    """
    saved_path = sd.generate(prompt=prompt, output_path="output.png", width=1024, height=1024, num_inference_steps=100)
    print(f"Saved: {saved_path}")


