from transformers import MarianMTModel, MarianTokenizer
import torch
langs = [
    ("en", "fr"), ("en", "es"), ("en", "de"), ("en", "it"), ("en", "pt"), ("en", "hi"), ("en", "zh"), ("en", "ja")
]
results = {}
test_text = "The government announced a new policy today."
for src, tgt in langs:
    model_name = f"Helsinki-NLP/opus-mt-{src}-{tgt}"
    try:
        tokenizer = MarianTokenizer.from_pretrained(model_name)
        model = MarianMTModel.from_pretrained(model_name)
        inputs = tokenizer(test_text, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.to('cuda') for k, v in inputs.items()}
        translated = model.generate(**inputs)
        result = tokenizer.decode(translated[0], skip_special_tokens=True)
        results[f"{src}-{tgt}"] = result
    except Exception as e:
        results[f"{src}-{tgt}"] = str(e)
print(results)
