"""
Week 3 Day 3 - Tokenizers (local version of the course Colab)

Adapted from the Colab notebook to run locally on CPU:
- No pip installs / google.colab / nvidia-smi: tokenizers don't need a GPU.
- HF token comes from .env (HF_TOKEN) instead of Colab secrets.
- Llama 3.1 is gated by Meta: if you don't have a token / approved access,
  those sections are skipped and the public models (Phi-4, DeepSeek, Qwen) still run.

Run from the week3 folder:  uv run day3_colabcode.py
"""

import os
import sys

from dotenv import load_dotenv
from huggingface_hub import login
from transformers import AutoTokenizer

# Some tokenizers (e.g. DeepSeek) use characters like the full-width bar '｜'
# that the default Windows console encoding (cp1252) can't print.
sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# Sign in to Hugging Face (optional - only needed for gated models like Llama)
# ---------------------------------------------------------------------------

load_dotenv(override=True)
hf_token = os.getenv("HF_TOKEN")
if hf_token and hf_token.startswith("hf_"):
    print("HF key looks good so far")
    login(hf_token)
else:
    print("HF_TOKEN not set in .env - gated models (Llama 3.1) will be skipped")


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def load_tokenizer(name):
    """Load a tokenizer, returning None (with a message) if it isn't accessible."""
    try:
        return AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    except Exception as e:
        print(f"Could not load {name}: {type(e).__name__}: {str(e).splitlines()[0]}")
        return None


# ---------------------------------------------------------------------------
# Llama 3.1 base tokenizer
# ---------------------------------------------------------------------------

section("Llama 3.1 tokenizer")
tokenizer = load_tokenizer("meta-llama/Meta-Llama-3.1-8B")

if tokenizer:
    text = "I am excited to show Tokenizers in action to my LLM engineers"
    tokens = tokenizer.encode(text)
    print(tokens)

    character_count = len(text)
    word_count = len(text.split(" "))
    token_count = len(tokens)
    print(f"There are {character_count} characters, {word_count} words and {token_count} tokens")

    print(tokenizer.decode(tokens))
    print(tokenizer.batch_decode(tokens))
    print(tokenizer.get_added_vocab())
    print("Vocab size:", len(tokenizer.vocab))

# ---------------------------------------------------------------------------
# Instruct variants & chat templates
# ---------------------------------------------------------------------------

messages = [
    {"role": "system", "content": "You are a helpful assistant"},
    {"role": "user", "content": "Tell a light-hearted joke for a room of Data Scientists"},
]

section("Llama 3.1 Instruct - chat template")
tokenizer = load_tokenizer("meta-llama/Meta-Llama-3.1-8B-Instruct")

if tokenizer:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    print(prompt)

# The "Aha" moment: messages -> tagged text -> tokens -> token IDs.
# The input to an LLM is a sequence of Token IDs; the output is the
# probability distribution of the next Token ID.

# ---------------------------------------------------------------------------
# Trying new models
# ---------------------------------------------------------------------------

PHI4 = "microsoft/Phi-4-mini-instruct"
DEEPSEEK = "deepseek-ai/DeepSeek-V3.1"
QWEN_CODER = "Qwen/Qwen2.5-Coder-7B-Instruct"

text = "I am curiously excited to show Hugging Face Tokenizers in action to my LLM engineers"

section("Llama vs Phi 4 - tokens")
phi4_tokenizer = load_tokenizer(PHI4)

if tokenizer:
    print("Llama:")
    tokens = tokenizer.encode(text)
    print(tokens)
    print(tokenizer.batch_decode(tokens))
if phi4_tokenizer:
    print("\nPhi 4:")
    tokens = phi4_tokenizer.encode(text)
    print(tokens)
    print(phi4_tokenizer.batch_decode(tokens))

section("Llama vs Phi 4 - chat templates")
if tokenizer:
    print("Llama:")
    print(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
if phi4_tokenizer:
    print("\nPhi 4:")
    print(phi4_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

section("Llama vs Phi 4 vs DeepSeek - token IDs")
deepseek_tokenizer = load_tokenizer(DEEPSEEK)

for name, tok in [("Llama", tokenizer), ("Phi 4", phi4_tokenizer), ("DeepSeek", deepseek_tokenizer)]:
    if tok:
        print(f"{name}: {tok.encode(text)}\n")

section("Chat templates compared")
for name, tok in [("Llama", tokenizer), ("Phi", phi4_tokenizer), ("DeepSeek", deepseek_tokenizer)]:
    if tok:
        print(f"{name}:")
        print(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        print()

section("Qwen 2.5 Coder - tokenizing code")
qwen_tokenizer = load_tokenizer(QWEN_CODER)

if qwen_tokenizer:
    code = """
def hello_world(person):
  print("Hello", person)
"""
    tokens = qwen_tokenizer.encode(code)
    for token in tokens:
        print(f"{token}={qwen_tokenizer.decode(token)}")
