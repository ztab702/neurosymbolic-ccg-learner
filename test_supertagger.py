from transformers import AutoTokenizer, AutoModelForTokenClassification
import torch
import pandas as pd
import ast
from transformers import DistilBertConfig, DistilBertForTokenClassification
from transformers import AutoConfig
import nltk
import torch.nn.functional as F

nltk.download('punkt_tab')

def load_supertagger(model_dir: str):
    config = AutoConfig.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir, config=config)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model.eval()

    id2label = {int(i): lab for i, lab in config.id2label.items()}

    return model, tokenizer, id2label


def predict_tags_full_distribution(sentence, model, tokenizer, id2label):
  if type(sentence) == str:
    sentence = nltk.word_tokenize(sentence)
  inputs = tokenizer(sentence, is_split_into_words=True, return_tensors="pt", truncation=True)
  inputs.pop("token_type_ids", None)
  with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits
    predictions = F.softmax(logits, dim=-1)
    word_ids = inputs.word_ids()
    previous_word_idx = None
    tagged = []
    for idx, word_idx in enumerate(word_ids):
      if word_idx is None:
        continue
      if word_idx != previous_word_idx:
        prob_dist = predictions[0, idx]
        label_probs = {id2label[i]: prob_dist[i].item() for i in range(prob_dist.shape[-1])}
        tagged.append((sentence[word_idx], label_probs))
        previous_word_idx = word_idx
  return tagged

def predict_tags_full_distribution_with_temp(sentence, model, tokenizer, id2label, tau: float = 1.0):
    """
    Returns a list of (word, {label: prob}) using temperature-scaled softmax.
    tau > 1.0  => flatter (less confident, less weight)
    tau < 1.0  => sharper (more confident, more weight)
    """
    if type(sentence) == str:
        sentence = nltk.word_tokenize(sentence)

    inputs = tokenizer(sentence, is_split_into_words=True, return_tensors="pt", truncation=True)
    inputs.pop("token_type_ids", None)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits / tau #temperature scaling
        probs  = F.softmax(logits, dim=-1)

    word_ids = inputs.word_ids()
    previous_word_idx = None
    tagged = []
    for idx, word_idx in enumerate(word_ids):
        if word_idx is None:
            continue
        if word_idx != previous_word_idx:
            prob_dist = probs[0, idx]
            label_probs = {id2label[i]: prob_dist[i].item() for i in range(prob_dist.shape[-1])}
            tagged.append((sentence[word_idx], label_probs))
            previous_word_idx = word_idx
    return tagged


