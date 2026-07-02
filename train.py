"""
Fine-tune BERT on SQuAD 2.0.

Usage:
    python train.py \
        --train_file data/squad/train-v2.0.json \
        --dev_file   data/squad/dev-v2.0.json \
        --model_name bert-base-uncased \
        --output_dir checkpoints/bert-squad2 \
        --epochs 3 \
        --batch_size 16 \
        --learning_rate 3e-5

The script will:
  1. Load and preprocess SQuAD 2.0 (with caching).
  2. Fine-tune BertForQuestionAnswering.
  3. Save the best checkpoint (by dev F1) to --output_dir.
  4. Print EM / F1 after every epoch.
"""

import argparse
import json
import logging
import os
import time

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from transformers import BertTokenizerFast, get_linear_schedule_with_warmup

from src.data_utils import SquadDataset, load_and_cache_features
from src.metrics import evaluate_squad
from src.model import BertQA

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune BERT on SQuAD 2.0")
    parser.add_argument("--train_file", required=True, help="Path to train-v2.0.json")
    parser.add_argument("--dev_file", required=True, help="Path to dev-v2.0.json")
    parser.add_argument("--model_name", default="bert-base-uncased",
                        help="Pretrained model name or path (default: bert-base-uncased)")
    parser.add_argument("--output_dir", default="checkpoints/bert-squad2",
                        help="Directory to save the best model checkpoint")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1,
                        help="Accumulate gradients over N steps before updating")
    parser.add_argument("--learning_rate", type=float, default=3e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.1,
                        help="Fraction of total steps used for linear warmup")
    parser.add_argument("--max_seq_length", type=int, default=384)
    parser.add_argument("--doc_stride", type=int, default=128)
    parser.add_argument("--max_query_length", type=int, default=64)
    parser.add_argument("--null_score_diff_threshold", type=float, default=0.0,
                        help="Threshold for predicting no-answer (SQuAD 2.0)")
    parser.add_argument("--max_answer_length", type=int, default=30)
    parser.add_argument("--cache_dir", default="data/cache")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed: int):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # ── Tokenizer & model ────────────────────────────────────────────────────
    logger.info(f"Loading tokenizer and model: {args.model_name}")
    tokenizer = BertTokenizerFast.from_pretrained(args.model_name)
    model = BertQA(args.model_name).to(device)

    # ── Dataset ──────────────────────────────────────────────────────────────
    train_examples, train_features = load_and_cache_features(
        data_file=args.train_file,
        tokenizer=tokenizer,
        max_seq_length=args.max_seq_length,
        doc_stride=args.doc_stride,
        max_query_length=args.max_query_length,
        is_training=True,
        cache_dir=args.cache_dir,
    )
    dev_examples, dev_features = load_and_cache_features(
        data_file=args.dev_file,
        tokenizer=tokenizer,
        max_seq_length=args.max_seq_length,
        doc_stride=args.doc_stride,
        max_query_length=args.max_query_length,
        is_training=False,
        cache_dir=args.cache_dir,
    )

    train_dataset = SquadDataset(train_features)
    dev_dataset = SquadDataset(dev_features)

    train_loader = DataLoader(
        train_dataset,
        sampler=RandomSampler(train_dataset),
        batch_size=args.batch_size,
    )
    dev_loader = DataLoader(
        dev_dataset,
        sampler=SequentialSampler(dev_dataset),
        batch_size=args.batch_size * 2,
    )

    # ── Optimizer & scheduler ────────────────────────────────────────────────
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": 0.01,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate)
    total_steps = (len(train_loader) // args.gradient_accumulation_steps) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # ── Training loop ────────────────────────────────────────────────────────
    logger.info(f"Training for {args.epochs} epochs | {len(train_dataset):,} examples")
    logger.info(f"Batch size {args.batch_size} | Accumulation steps {args.gradient_accumulation_steps}")
    logger.info(f"Total optimizer steps: {total_steps} | Warmup steps: {warmup_steps}")

    os.makedirs(args.output_dir, exist_ok=True)
    best_f1 = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / args.gradient_accumulation_steps
            loss.backward()
            epoch_loss += outputs.loss.item()

            if step % args.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if step % 200 == 0:
                elapsed = time.time() - t0
                logger.info(
                    f"Epoch {epoch} | Step {step}/{len(train_loader)} "
                    f"| Loss {epoch_loss / step:.4f} | {elapsed:.0f}s"
                )

        avg_loss = epoch_loss / len(train_loader)
        logger.info(f"Epoch {epoch} complete | Avg loss: {avg_loss:.4f}")

        # ── Evaluation ───────────────────────────────────────────────────────
        logger.info("Running evaluation on dev set...")
        predictions, na_probs = _predict(model, dev_loader, dev_features, tokenizer, args, device)
        metrics = evaluate_squad(args.dev_file, predictions, na_probs, args.null_score_diff_threshold)
        logger.info(
            f"Epoch {epoch} dev | EM: {metrics['exact']:.2f} | F1: {metrics['f1']:.2f} "
            f"| HasAns F1: {metrics.get('HasAns_f1', 0):.2f} "
            f"| NoAns EM: {metrics.get('NoAns_exact', 0):.2f}"
        )

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            model.save(args.output_dir)
            tokenizer.save_pretrained(args.output_dir)
            with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
                json.dump(metrics, f, indent=2)
            logger.info(f"New best F1 {best_f1:.2f} — checkpoint saved to {args.output_dir}")

    logger.info(f"Training complete. Best dev F1: {best_f1:.2f}")


def _predict(model, data_loader, features, tokenizer, args, device):
    """Run inference and decode answer spans for all features."""
    model.eval()
    all_start_logits = []
    all_end_logits = []

    with torch.no_grad():
        for batch in data_loader:
            batch = {k: v.to(device) for k, v in batch.items() if k not in ("start_positions", "end_positions")}
            outputs = model.bert(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                token_type_ids=batch["token_type_ids"],
            )
            all_start_logits.extend(outputs.start_logits.cpu().tolist())
            all_end_logits.extend(outputs.end_logits.cpu().tolist())

    predictions = {}
    na_probs = {}

    for i, feature in enumerate(features):
        start_logits = all_start_logits[i]
        end_logits = all_end_logits[i]

        null_score = start_logits[0] + end_logits[0]

        best_score = -1e9
        best_start = best_end = 0
        n_best = 20
        start_indices = sorted(range(len(start_logits)), key=lambda x: start_logits[x], reverse=True)[:n_best]
        end_indices = sorted(range(len(end_logits)), key=lambda x: end_logits[x], reverse=True)[:n_best]

        for start in start_indices:
            for end in end_indices:
                if start == 0 or end == 0:
                    continue
                if end < start or (end - start + 1) > args.max_answer_length:
                    continue
                score = start_logits[start] + end_logits[end]
                if score > best_score:
                    best_score = score
                    best_start, best_end = start, end

        score_diff = null_score - best_score
        qas_id = feature.qas_id

        if score_diff > args.null_score_diff_threshold:
            predictions[qas_id] = ""
        else:
            # Decode the predicted token span back to a text string
            input_ids = feature.input_ids
            tokens = tokenizer.convert_ids_to_tokens(input_ids[best_start: best_end + 1])
            answer = tokenizer.convert_tokens_to_string(tokens)
            predictions[qas_id] = answer

        import torch as _torch
        na_probs[qas_id] = _torch.sigmoid(_torch.tensor(score_diff)).item()

    return predictions, na_probs


if __name__ == "__main__":
    args = parse_args()
    train(args)
