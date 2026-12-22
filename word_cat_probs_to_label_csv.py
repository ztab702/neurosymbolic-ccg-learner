"""Convert a *_word_cat_probs.csv (written by the extract-annotations / hybrid scripts)
into the tokens/labels CSV read by train_supertagger.py. For every word, keep the
category with the highest probability.


Usage: python word_cat_probs_to_label_csv.py experiments/<name>_word_cat_probs.csv out_label_map.csv
"""
import sys
import pandas as pd

df = pd.read_csv(sys.argv[1])

sentences_df = {}
current_sentence = None
current_token = None
max_label = None
max_prob = -1

for _, row in df.iterrows():
    sent_idx = row['sentence_index']
    token = row['word']
    label = row['category']
    prob = row['prob']

    if sent_idx != current_sentence:
        if current_sentence is not None and current_token is not None:
            sentences_df[current_sentence]['tokens'].append(current_token)
            sentences_df[current_sentence]['labels'].append(max_label)
        current_sentence = sent_idx
        sentences_df[current_sentence] = {'tokens': [], 'labels': []}
        current_token = token
        max_label = label
        max_prob = prob
        continue

    if token != current_token:
        sentences_df[sent_idx]['tokens'].append(current_token)
        sentences_df[sent_idx]['labels'].append(max_label)
        current_token = token
        max_label = label
        max_prob = prob
    else:
        if prob > max_prob:
            max_label = label
            max_prob = prob

if current_token is not None:
    sentences_df[current_sentence]['tokens'].append(current_token)
    sentences_df[current_sentence]['labels'].append(max_label)

sentences = [{'tokens': v['tokens'], 'labels': v['labels']} for v in sentences_df.values()]
pd.DataFrame(sentences).to_csv(sys.argv[2], index=False)
