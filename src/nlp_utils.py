import hashlib
import requests
def check_plagiarism(text):
    """
    Simple plagiarism check using a public API (e.g., text similarity search).
    Returns a dict with 'plagiarized' (bool) and 'sources' (list of URLs or None).
    """
    # Example using text analysis API (replace with a real plagiarism API for production)
    # Here, we use a hash-based dummy check for demonstration.
    text_hash = hashlib.md5(text.encode('utf-8')).hexdigest()
    # Simulate: If hash ends with '0', mark as plagiarized (for demo only)
    plagiarized = text_hash.endswith('0')
    sources = [f'https://example.com/source/{text_hash}'] if plagiarized else []
    return {'plagiarized': plagiarized, 'sources': sources}
def short_summary(text, topic=None):
    model = BartForConditionalGeneration.from_pretrained("facebook/bart-large-cnn")
    tokenizer = BartTokenizer.from_pretrained("facebook/bart-large-cnn")
    prompt = f"Short summary of the following news{' focusing on ' + topic if topic else ''}:\n\n{text}"
    inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
    summary_ids = model.generate(inputs["input_ids"], max_length=60, min_length=20, num_beams=4, early_stopping=True)
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary

import torch
from transformers import pipeline, MarianMTModel, MarianTokenizer, BartForConditionalGeneration, BartTokenizer
from langdetect import detect
import re

SUPPORTED_TRANSLATION_MODELS = {
    'fr': 'Helsinki-NLP/opus-mt-en-fr',
    'es': 'Helsinki-NLP/opus-mt-en-es',
    'de': 'Helsinki-NLP/opus-mt-en-de',
    'it': 'Helsinki-NLP/opus-mt-en-it',
    'hi': 'Helsinki-NLP/opus-mt-en-hi',
    'zh': 'Helsinki-NLP/opus-mt-en-zh',
}

TOPICS = ["politics", "sports", "finance", "technology", "science", "biology", "taxonomy", "species", "discovery", "research"]

def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def detect_topic(text):
    classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    result = classifier(text[:1000], TOPICS)
    return result['labels'][0]

def chunk_text(text, max_tokens=450):
    sentences = re.split(r'(?<=[.!?]) +', text)
    chunks = []
    current = ''
    for sent in sentences:
        if len((current + sent).split()) > max_tokens:
            if current:
                chunks.append(current.strip())
                current = ''
        current += sent + ' '
    if current:
        chunks.append(current.strip())
    return chunks

def summarize_text(text, topic=None):
    model = BartForConditionalGeneration.from_pretrained("facebook/bart-large-cnn")
    tokenizer = BartTokenizer.from_pretrained("facebook/bart-large-cnn")
    chunks = chunk_text(text)
    summaries = []
    for chunk in chunks:
        if topic:
            prompt = f"Summarize the following news focusing only on {topic} aspects:\n\n{chunk}"
        else:
            prompt = chunk
        inputs = tokenizer(prompt, return_tensors="pt", max_length=1024, truncation=True)
        summary_ids = model.generate(inputs["input_ids"], max_length=250, min_length=100, num_beams=4, early_stopping=True)
        summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        summaries.append(summary)
    # Deduplicate sentences
    all_sents = []
    for s in summaries:
        all_sents.extend(re.split(r'(?<=[.!?]) +', s))
    seen = set()
    deduped = []
    for sent in all_sents:
        st = sent.strip()
        if st and st not in seen:
            deduped.append(st)
            seen.add(st)
    return ' '.join(deduped)

def extract_keywords(summary, top_n=8):
    words = re.findall(r'\b\w{5,}\b', summary.lower())
    freq = {}
    for w in words:
        freq[w] = freq.get(w, 0) + 1
    sorted_words = sorted(freq.items(), key=lambda x: x[1], reverse=True)
    return [w for w, _ in sorted_words[:top_n]]

def translate_text(text, target_language="hi"):
    detected_lang = detect(text)
    if detected_lang == target_language:
        return text
    if target_language not in SUPPORTED_TRANSLATION_MODELS:
        return text  # fallback: no model
    model_name = SUPPORTED_TRANSLATION_MODELS[target_language]
    model = MarianMTModel.from_pretrained(model_name)
    tokenizer = MarianTokenizer.from_pretrained(model_name)
    chunks = chunk_text(text, max_tokens=200)
    translations = []
    for chunk in chunks:
        inputs = tokenizer(chunk, return_tensors="pt", truncation=True, padding=True)
        translated = model.generate(**inputs, max_length=512)
        out = tokenizer.decode(translated[0], skip_special_tokens=True)
        # Remove filler sentences (e.g., "This is a summary." or repeated phrases)
        out = re.sub(r'(यह एक सारांश है|यह एक संक्षिप्त विवरण है|This is a summary\.?|Summary:|^\s*\.+\s*$)', '', out, flags=re.IGNORECASE)
        translations.append(out.strip())
    # Remove empty or very short sentences
    filtered = [s for s in translations if len(s.strip()) > 10]
    return ' '.join(filtered)

def process_news(text, target_language="hi", topic=None):
    cleaned = clean_text(text)
    detected_topic = topic or detect_topic(cleaned)
    summary = summarize_text(cleaned, detected_topic)
    shortsum = short_summary(cleaned, detected_topic)
    keywords = extract_keywords(summary)
    translated_full = translate_text(cleaned, target_language)
    translated_summary = translate_text(summary, target_language)
    plagiarism = check_plagiarism(cleaned)
    return {
        "detected_topic": detected_topic,
        "english_summary": summary,
        "short_summary": shortsum,
        "translated": translated_full,
        "translated_summary": translated_summary,
        "keywords": keywords,
        "plagiarism": plagiarism,
    }