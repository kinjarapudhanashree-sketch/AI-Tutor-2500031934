# BPE Tokenization using pre-trained GPT-2 tokenizer
from transformers import AutoTokenizer
from collections import Counter

tokenizer = AutoTokenizer.from_pretrained("gpt2")

text = input("Enter a sentence: ") or "I love programming in Python!"

tokens = tokenizer.tokenize(text)
token_ids = tokenizer.convert_tokens_to_ids(tokens)

print("Original Sentence:", text)
print("BPE Tokens:", tokens)
print("Token IDs:", token_ids)
print("Length of BPE Tokens:", len(tokens))