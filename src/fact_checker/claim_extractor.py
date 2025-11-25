from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from dataclasses import dataclass
from typing import List

# ================================
# Load T5 Model + Tokenizer
# ================================
tokenizer = AutoTokenizer.from_pretrained("t5-small", cache_dir="./my_models")
model = AutoModelForSeq2SeqLM.from_pretrained("t5-small", cache_dir="./my_models")

def extract_claim_t5(text: str) -> str:
    input_text = (
        "from the input, extract the important statement part and leave another part out -\n"
        "input: " + text
    )

    inputs = tokenizer.encode(input_text, return_tensors="pt")

    outputs = model.generate(
        inputs,
        max_length=64,
        num_beams=4,
        early_stopping=True
    )

    claim = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return claim


# ================================
# ClaimExtractor using only T5
# ================================
@dataclass
class ClaimExtractor:

    def extract(self, text: str) -> List[str]:
        t5_output = extract_claim_t5(text).strip()
        return [t5_output]


# ================================
# Usage Example
# ================================
#if __name__ == "__main__":
#    extractor = ClaimExtractor()
#    text = "The government has announced a new AI policy to improve innovation."
#    claims = extractor.extract(text)
#    print(claims)