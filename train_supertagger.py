import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer
from transformers import DataCollatorForTokenClassification
import ast
from transformers import DistilBertConfig, DistilBertForTokenClassification
import numpy as np

df_ccg = pd.read_csv("joint_training_sentence_token_label_map.csv")
df_ccg["tokens"] = df_ccg["tokens"].apply(ast.literal_eval)
df_ccg["labels"] = df_ccg["labels"].apply(ast.literal_eval)
unique_labels = sorted({label for labels in df_ccg["labels"] for label in labels})
label2id = {label: id for id,label in enumerate(unique_labels)}
id2label = {id: label for label,id in label2id.items()}
dataset = Dataset.from_pandas(df_ccg)
tokenizer = AutoTokenizer.from_pretrained("distilbert/distilbert-base-uncased")

def tokenize_and_align_labels(example):
  tokenized_inputs = tokenizer(example["tokens"], truncation=True, is_split_into_words=True)
  word_ids = tokenized_inputs.word_ids()
  labels = []
  previous_word_idx = None
  for word_idx in word_ids:
    if word_idx is None:
      labels.append(-100)
    elif word_idx != previous_word_idx:
      labels.append(label2id[example["labels"][word_idx]])
    else:
      labels.append(-100)
    previous_word_idx = word_idx
  tokenized_inputs["labels"] = labels
  return tokenized_inputs

tokenized_dataset = dataset.map(tokenize_and_align_labels)
data_collator = DataCollatorForTokenClassification(tokenizer)
config = DistilBertConfig.from_pretrained("distilbert-base-uncased")
config.num_labels = len(label2id)
config.dropout = 0.0
config.label2id = label2id
config.id2label = id2label

model = AutoModelForTokenClassification.from_pretrained("distilbert/distilbert-base-uncased", config = config)

training_args = TrainingArguments(output_dir="joint-supertagger", learning_rate=2e-5,
                                  per_device_train_batch_size=1, num_train_epochs=1, save_strategy="epoch",
                                  logging_steps=10, weight_decay = 0.01, save_total_limit=1, 
                                  logging_dir="./logs", logging_strategy="steps", report_to="none")

trainer = Trainer(model=model, args=training_args, train_dataset=tokenized_dataset, processing_class=tokenizer, data_collator=data_collator)

trainer.train()

tokenizer.save_pretrained("joint-supertagger")
model.save_pretrained("joint-supertagger")
