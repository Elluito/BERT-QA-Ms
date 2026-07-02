"""
Evaluate a fine-tuned BERT QA model on SQuAD 2.0 dev set.

Usage:
    python evaluate.py \
        --dev_file   data/squad/dev-v2.0.json \
        --model_dir  checkpoints/bert-squad2 \
        --output_file predictions.json
"""

import argparse
import json
import logging

import torch
from torch.utils.data import DataLoader, SequentialSampler
from transformers import BertTokenizerFast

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
    parser = argparse.ArgumentParser(description="Evaluate BERT QA on SQuAD 2.0")
    parser.add_argument("--dev_file", required=True, help="Path to dev-v2.0.json")
    parser.add_argument("--model_dir", required=True, help="Path to saved model checkpoint")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_seq_length", type=int, default=384)
    parser.add_argument("--doc_stride", type=int, default=128)
    parser.add_argument("--max_query_length", type=int, default=64)
    parser.add_argument("--max_answer_length", type=int, default=30)
    parser.add_argument("--null_score_diff_threshold", type=float, default=0.0)
    parser.add_argument("--cache_dir", default="data/cache")
    parser.add_argument("--output_file", default="predictions.json",
                        help="Where to write the predictions JSON")
    parser.add_argument("--na_prob_file", default="na_prob.json",
                        help="Where to write the no-answer probabilities JSON")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    logger.info(f"Loading model from {args.model_dir}")
    tokenizer = BertTokenizerFast.from_pretrained(args.model_dir)
    model = BertQA.load(args.model_dir).to(device)
    model.eval()

    _, dev_features = load_and_cache_features(
        data_file=args.dev_file,
        tokenizer=tokenizer,
        max_seq_length=args.max_seq_length,
        doc_stride=args.doc_stride,
        max_query_length=args.max_query_length,
        is_training=False,
        cache_dir=args.cache_dir,
    )

    dev_dataset = SquadDataset(dev_features)
    dev_loader = DataLoader(
        dev_dataset,
        sampler=SequentialSampler(dev_dataset),
        batch_size=args.batch_size,
    )

    logger.info(f"Running inference on {len(dev_dataset):,} features...")
    all_start_logits, all_end_logits = [], []
    with torch.no_grad():
        for batch in dev_loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            seg = batch["token_type_ids"].to(device)
            out = model.bert(input_ids=ids, attention_mask=mask, token_type_ids=seg)
            all_start_logits.extend(out.start_logits.cpu().tolist())
            all_end_logits.extend(out.end_logits.cpu().tolist())

    predictions, na_probs = {}, {}
    for i, feat in enumerate(dev_features):
        s_log = all_start_logits[i]
        e_log = all_end_logits[i]
        null_score = s_log[0] + e_log[0]

        n_best = 20
        starts = sorted(range(len(s_log)), key=lambda x: s_log[x], reverse=True)[:n_best]
        ends = sorted(range(len(e_log)), key=lambda x: e_log[x], reverse=True)[:n_best]

        best_score, best_start, best_end = -1e9, 0, 0
        for start in starts:
            for end in ends:
                if start == 0 or end == 0 or end < start:
                    continue
                if (end - start + 1) > args.max_answer_length:
                    continue
                score = s_log[start] + e_log[end]
                if score > best_score:
                    best_score, best_start, best_end = score, start, end

        score_diff = null_score - best_score
        if score_diff > args.null_score_diff_threshold:
            predictions[feat.qas_id] = ""
        else:
            tokens = tokenizer.convert_ids_to_tokens(feat.input_ids[best_start: best_end + 1])
            predictions[feat.qas_id] = tokenizer.convert_tokens_to_string(tokens)

        import torch as _torch
        na_probs[feat.qas_id] = _torch.sigmoid(_torch.tensor(score_diff)).item()

    with open(args.output_file, "w") as f:
        json.dump(predictions, f, indent=2)
    with open(args.na_prob_file, "w") as f:
        json.dump(na_probs, f, indent=2)

    logger.info(f"Predictions written to {args.output_file}")

    metrics = evaluate_squad(
        args.dev_file, predictions, na_probs, args.null_score_diff_threshold
    )
    logger.info("Results:")
    for k, v in metrics.items():
        logger.info(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()
