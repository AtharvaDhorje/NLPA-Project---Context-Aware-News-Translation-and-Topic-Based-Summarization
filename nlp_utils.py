import re
import nltk
import spacy
from transformers import MarianMTModel, MarianTokenizer
from transformers import AutoModelForSeq2SeqLM
import torch

# Download NLTK data if not present
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

# Load SpaCy model for English
try:
    nlp_spacy = spacy.load('en_core_web_sm')
except OSError:
    from spacy.cli import download
    download('en_core_web_sm')
    nlp_spacy = spacy.load('en_core_web_sm')

# Singleton for HuggingFace models (direct usage, not pipeline)
class ModelSingleton:
    _translator_model = None
    _translator_tokenizer = None
    _current_lang_pair = None

    @staticmethod
    def get_translator(src_lang="en", tgt_lang="fr"):
        lang_pair = f"{src_lang}-{tgt_lang}"
        if ModelSingleton._translator_model is None or ModelSingleton._current_lang_pair != lang_pair:
            try:
                print(f"Loading translator model: Helsinki-NLP/opus-mt-{lang_pair}")
                ModelSingleton._translator_tokenizer = MarianTokenizer.from_pretrained(f"Helsinki-NLP/opus-mt-{lang_pair}")
                ModelSingleton._translator_model = MarianMTModel.from_pretrained(f"Helsinki-NLP/opus-mt-{lang_pair}")
                ModelSingleton._current_lang_pair = lang_pair
                # Move to GPU if available
                if torch.cuda.is_available():
                    ModelSingleton._translator_model.to('cuda')
                print(f"Translator loaded successfully for {lang_pair}")
            except Exception as e:
                print(f"Error loading translator: {e}")
                ModelSingleton._translator_model = None
                ModelSingleton._translator_tokenizer = None
        return ModelSingleton._translator_model, ModelSingleton._translator_tokenizer

# Preprocessing
stopwords = set(nltk.corpus.stopwords.words('english'))
def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s\.,!?]", "", text)
    return text.strip()

def tokenize_sentences(text):
    return nltk.sent_tokenize(text)

def filter_sentences_by_topic(sentences, topic):
    # Simple keyword-based filtering
    topic_keywords = {
        "politics": ["election", "government", "policy", "minister", "vote", "parliament", "president", "political"],
        "sports": ["game", "match", "tournament", "player", "score", "goal", "team", "coach", "league"],
        "finance": ["market", "stock", "finance", "economy", "investment", "bank", "trade", "revenue", "profit"],
        "technology": ["technology", "software", "hardware", "AI", "artificial intelligence", "computer", "internet", "startup", "app", "device"]
    }
    keywords = topic_keywords.get(topic.lower(), [])
    filtered = [s for s in sentences if any(kw.lower() in s.lower() for kw in keywords)]
    # Fallback: if nothing found, return all
    return filtered if filtered else sentences

def summarize_text(text, min_length=30, max_length=130):
    # Improved extractive summarization for large texts
    try:
        sentences = nltk.sent_tokenize(text)
        if len(sentences) <= 3:
            return text

        # If text is very long, chunk and summarize each chunk, then combine
        chunk_size = 15  # sentences per chunk
        chunks = [sentences[i:i+chunk_size] for i in range(0, len(sentences), chunk_size)]
        chunk_summaries = []
        for chunk in chunks:
            scored = []
            for sent in chunk:
                score = len(sent.split())
                important_words = ['important', 'key', 'major', 'significant', 'according', 'report', 'said', 'announced']
                for word in important_words:
                    if word in sent.lower():
                        score += 5
                scored.append((score, sent))
            scored.sort(reverse=True)
            summary_sentences = [s for _, s in scored[:2]]  # Take top 2 per chunk
            chunk_summaries.extend(summary_sentences)

        # Remove duplicates and join
        seen = set()
        final_summary = []
        for sent in chunk_summaries:
            sent_clean = sent.strip()
            if sent_clean and sent_clean not in seen:
                seen.add(sent_clean)
                final_summary.append(sent_clean)

        # Truncate if too long
        summary = ' '.join(final_summary)
        if len(summary.split()) > max_length:
            summary = ' '.join(summary.split()[:max_length])
        return summary if summary else text[:200]
    except Exception as e:
        print(f"Summarization error: {e}")
        # Ultimate fallback
        sentences = nltk.sent_tokenize(text)
        return ' '.join(sentences[:3])

def translate_text(text, src_lang, tgt_lang):
    model, tokenizer = ModelSingleton.get_translator(src_lang, tgt_lang)
    if model is None or tokenizer is None:
        return f"[Translation to {tgt_lang} unavailable] {text[:200]}..."
    try:
        # Split text into paragraphs for better context preservation
        paragraphs = [p.strip() for p in text.split('\n') if p.strip()]
        if not paragraphs:
            paragraphs = [text]
        translations = []
        for para in paragraphs:
            # Further split into sentences and chunk by token length
            sentences = nltk.sent_tokenize(para)
            max_tokens = 450
            chunks = []
            current_chunk = []
            current_len = 0
            for sent in sentences:
                sent_tokens = len(tokenizer.tokenize(sent))
                if current_len + sent_tokens > max_tokens and current_chunk:
                    chunks.append(' '.join(current_chunk))
                    current_chunk = [sent]
                    current_len = sent_tokens
                else:
                    current_chunk.append(sent)
                    current_len += sent_tokens
            if current_chunk:
                chunks.append(' '.join(current_chunk))
            for chunk in chunks:
                inputs = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=512)
                if torch.cuda.is_available():
                    inputs = {k: v.to('cuda') for k, v in inputs.items()}
                translated = model.generate(**inputs)
                result = tokenizer.decode(translated[0], skip_special_tokens=True)
                translations.append(result)
        # Remove repeated sentences in the final translation
        seen = set()
        final_lines = []
        for para in translations:
            for line in para.split('. '):
                line_clean = line.strip()
                if line_clean and line_clean not in seen:
                    seen.add(line_clean)
                    final_lines.append(line_clean)
        return '. '.join(final_lines)
    except Exception as e:
        print(f"Translation error: {e}")
        return f"[Translation failed] {text[:200]}..."

def detect_topic(text):
    # Simple keyword-based detection
    topic_keywords = {
        "politics": ["election", "government", "policy", "minister", "vote", "parliament", "president", "political"],
        "sports": ["game", "match", "tournament", "player", "score", "goal", "team", "coach", "league"],
        "finance": ["market", "stock", "finance", "economy", "investment", "bank", "trade", "revenue", "profit"],
        "technology": ["technology", "software", "hardware", "AI", "artificial intelligence", "computer", "internet", "startup", "app", "device"]
    }
    text_lower = text.lower()
    for topic, keywords in topic_keywords.items():
        if any(kw.lower() in text_lower for kw in keywords):
            return topic
    return "general"
