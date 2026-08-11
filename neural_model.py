from transformers import MBartForConditionalGeneration, MBart50TokenizerFast
import torch

# Load model (first run downloads ~2.4 GB)
model_name = "Mdkaif2782/banglish-to-bangla"
tokenizer = MBart50TokenizerFast.from_pretrained(model_name)
model = MBartForConditionalGeneration.from_pretrained(model_name)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

def banglish_to_bangla_neural(text: str, max_length: int = 128) -> str:
    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length
    ).to(device)

    generated = model.generate(
        **inputs,
        decoder_start_token_id=tokenizer.lang_code_to_id["bn_IN"],
        max_length=max_length,
        num_beams=5,
        early_stopping=True
    )

    return tokenizer.decode(generated[0], skip_special_tokens=True)

if __name__ == "__main__":
    print("Banglish → Bangla Converter (Neural)")
    print("Type 'exit' to quit\n")
    
    while True:
        text = input("Banglish: ").strip()
        if text.lower() in ["exit", "quit", "q"]:
            break
        if text:
            result = banglish_to_bangla_neural(text)
            print(f"Bangla  : {result}\n")