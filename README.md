# BERT-QA-Ms

Fine-tuning BERT for extractive Question Answering on **SQuAD 2.0**.

SQuAD 2.0 combines the 100 k questions from SQuAD 1.1 with ~50 k *unanswerable* questions,
so the model must learn both to extract an answer span **and** to abstain when the question
cannot be answered from the given context.

---

## Repository structure

```
BERT-QA-Ms/
├── train.py            — full fine-tuning script (CLI)
├── evaluate.py         — compute EM / F1 on the dev set
├── predict.py          — interactive or batch inference
├── requirements.txt
├── src/
│   ├── data_utils.py   — SQuAD 2.0 loading, tokenisation, caching
│   ├── model.py        — BertQA wrapper with span-extraction helper
│   └── metrics.py      — Exact Match and F1 (official SQuAD 2.0 scoring)
├── notebooks/
│   └── bert_squad2_walkthrough.ipynb  — step-by-step interactive tutorial
└── data/               — place SQuAD JSON files here
```

---

## Quick start

### 1  Install dependencies

```bash
pip install -r requirements.txt
```

Requires Python 3.9+ and PyTorch 2.0+. A GPU is strongly recommended for training.

### 2  Download SQuAD 2.0

```bash
mkdir -p data/squad
curl -L https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json \
     -o data/squad/train-v2.0.json
curl -L https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json \
     -o data/squad/dev-v2.0.json
```

Alternatively, the notebook downloads it automatically via `datasets`.

### 3  Fine-tune

```bash
python train.py \
  --train_file data/squad/train-v2.0.json \
  --dev_file   data/squad/dev-v2.0.json \
  --model_name bert-base-uncased \
  --output_dir checkpoints/bert-squad2 \
  --epochs 3 \
  --batch_size 16 \
  --learning_rate 3e-5
```

The script saves the **best checkpoint by dev F1** to `--output_dir`.

### 4  Evaluate

```bash
python evaluate.py \
  --dev_file  data/squad/dev-v2.0.json \
  --model_dir checkpoints/bert-squad2
```

### 5  Inference

```bash
# Interactive loop
python predict.py --model_dir checkpoints/bert-squad2

# Single question
python predict.py \
  --model_dir checkpoints/bert-squad2 \
  --context  "Marie Curie was born in Warsaw in 1867." \
  --question "Where was Marie Curie born?"

# Batch from JSON file [{context, question}, ...]
python predict.py --model_dir checkpoints/bert-squad2 --input_file examples.json
```

---

## Training arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--model_name` | `bert-base-uncased` | Pretrained model name or local path |
| `--epochs` | `3` | Number of training epochs |
| `--batch_size` | `16` | Per-GPU batch size |
| `--gradient_accumulation_steps` | `1` | Effective batch = `batch_size × accumulation` |
| `--learning_rate` | `3e-5` | Peak learning rate (linear warmup + decay) |
| `--warmup_ratio` | `0.1` | Fraction of steps used for warmup |
| `--max_seq_length` | `384` | Maximum total token length |
| `--doc_stride` | `128` | Overlap between context windows |
| `--null_score_diff_threshold` | `0.0` | No-answer threshold (higher → predict more no-answers) |

---

## Expected results

Trained for 3 epochs on a single A100 (~1 h for `bert-base`):

| Model | Exact Match | F1 |
|-------|-------------|-----|
| `bert-base-uncased` | ~72 | ~75 |
| `bert-large-uncased` | ~78 | ~81 |

---

## Interactive notebook

Open `notebooks/bert_squad2_walkthrough.ipynb` for a guided walkthrough covering:

1. SQuAD 2.0 dataset exploration
2. BERT tokenisation with sliding-window context
3. Model architecture (QA head visualisation)
4. Step-by-step manual training loop
5. Exact Match / F1 evaluation
6. Live interactive inference

Works in Jupyter, VS Code, or Google Colab (just install dependencies first).

---

## How it works

```
Input:  [CLS] question tokens [SEP] context tokens [SEP]
          ↓
        BERT encoder (12 layers)
          ↓
        Hidden states  [batch, seq_len, 768]
          ↓
        Linear(768 → 2)  per token
          ↓
        start_logits  [batch, seq_len]
        end_logits    [batch, seq_len]
```

**During training** — two cross-entropy losses, one for the start index and one for the
end index. For unanswerable questions both targets are 0 (`[CLS]`).

**During inference** — the best (start, end) pair is found by maximising
`start_logits[i] + end_logits[j]` subject to `i ≤ j` and span length ≤ `max_answer_length`.
If the no-answer score (`start[0] + end[0]`) exceeds the best span score by more than
`null_score_diff_threshold`, an empty string is returned.

---

## Customising the backbone

Any BERT-family model from the HuggingFace hub works as a drop-in replacement:

```bash
# RoBERTa
python train.py --model_name roberta-base ...

# Pre-fine-tuned checkpoint (faster convergence)
python train.py --model_name deepset/bert-base-cased-squad2 ...
```

---

## Origins

This repository is a clean re-implementation based on exploratory work in
[crispy-fiesta-OPQA](https://github.com/luisaam/crispy-fiesta-OPQA), rewritten to:

- use the modern HuggingFace `transformers` / `datasets` stack
- replace TensorFlow dependencies with pure PyTorch
- add SQuAD 2.0 no-answer support
- include a proper CLI and an interactive notebook
