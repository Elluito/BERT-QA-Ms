"""
Interactive inference with a fine-tuned BERT QA model.

Usage:
    # Interactive mode (loop until Ctrl-C)
    python predict.py --model_dir checkpoints/bert-squad2

    # Single prediction from CLI
    python predict.py \
        --model_dir checkpoints/bert-squad2 \
        --context "Marie Curie was a Polish physicist born in 1867." \
        --question "Where was Marie Curie born?"

    # Batch from a JSON file [{context, question}, ...]
    python predict.py --model_dir checkpoints/bert-squad2 --input_file examples.json
"""

import argparse
import json
import sys

import torch
from transformers import BertTokenizerFast

from src.model import BertQA


def parse_args():
    parser = argparse.ArgumentParser(description="Run BERT QA inference")
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--context", default=None)
    parser.add_argument("--question", default=None)
    parser.add_argument("--input_file", default=None,
                        help="JSON file with list of {context, question} dicts")
    parser.add_argument("--max_seq_length", type=int, default=384)
    parser.add_argument("--max_answer_length", type=int, default=30)
    parser.add_argument("--null_score_diff_threshold", type=float, default=0.0,
                        help="Threshold for predicting no-answer")
    return parser.parse_args()


def answer_question(
    model,
    tokenizer,
    context: str,
    question: str,
    max_seq_length: int,
    max_answer_length: int,
    null_score_diff_threshold: float,
    device: torch.device,
) -> dict:
    """Return the predicted answer span and a no-answer probability."""
    encoding = tokenizer(
        question,
        context,
        max_length=max_seq_length,
        truncation="only_second",
        padding="max_length",
        return_tensors="pt",
        return_offsets_mapping=True,
    )

    offset_mapping = encoding.pop("offset_mapping").squeeze(0)
    encoding = {k: v.to(device) for k, v in encoding.items()}

    model.eval()
    with torch.no_grad():
        outputs = model.bert(**encoding)

    start_logits = outputs.start_logits.squeeze(0).cpu()
    end_logits = outputs.end_logits.squeeze(0).cpu()

    # Mask question tokens (token_type_ids == 0) and [CLS]/[SEP] from candidates
    token_type_ids = encoding["token_type_ids"].squeeze(0).cpu()

    null_score = start_logits[0] + end_logits[0]
    best_score, best_start, best_end = -1e9, 0, 0

    for start in range(1, len(start_logits)):
        for end in range(start, min(start + max_answer_length, len(end_logits))):
            if token_type_ids[start] == 0 or token_type_ids[end] == 0:
                continue  # skip question tokens
            score = start_logits[start] + end_logits[end]
            if score > best_score:
                best_score, best_start, best_end = score, start, end

    score_diff = null_score - best_score
    na_prob = torch.sigmoid(torch.tensor(score_diff)).item()

    if score_diff > null_score_diff_threshold:
        return {"answer": "", "na_prob": na_prob, "is_impossible": True}

    # Map token positions back to character offsets
    char_start = offset_mapping[best_start][0].item()
    char_end = offset_mapping[best_end][1].item()
    answer = context[char_start:char_end]

    return {"answer": answer, "na_prob": na_prob, "is_impossible": False}


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model from {args.model_dir}...")
    tokenizer = BertTokenizerFast.from_pretrained(args.model_dir)
    model = BertQA.load(args.model_dir).to(device)

    kwargs = dict(
        model=model,
        tokenizer=tokenizer,
        max_seq_length=args.max_seq_length,
        max_answer_length=args.max_answer_length,
        null_score_diff_threshold=args.null_score_diff_threshold,
        device=device,
    )

    if args.input_file:
        with open(args.input_file) as f:
            examples = json.load(f)
        results = []
        for ex in examples:
            result = answer_question(context=ex["context"], question=ex["question"], **kwargs)
            results.append({**ex, **result})
            print(f"Q: {ex['question']}")
            print(f"A: {result['answer'] or '(unanswerable)'}")
            print(f"   no-answer prob: {result['na_prob']:.3f}\n")
        return

    if args.context and args.question:
        result = answer_question(context=args.context, question=args.question, **kwargs)
        print(f"Answer: {result['answer'] or '(unanswerable)'}")
        print(f"No-answer probability: {result['na_prob']:.3f}")
        return

    # Interactive mode
    print("BERT QA — interactive mode (Ctrl-C to quit)\n")
    context = ""
    try:
        while True:
            new_ctx = input("Context (leave blank to reuse previous):\n> ").strip()
            if new_ctx:
                context = new_ctx
            if not context:
                print("Please provide a context first.\n")
                continue
            question = input("Question: ").strip()
            if not question:
                continue
            result = answer_question(context=context, question=question, **kwargs)
            ans = result["answer"] if result["answer"] else "(unanswerable)"
            print(f"Answer: {ans}  [no-ans prob: {result['na_prob']:.3f}]\n")
    except KeyboardInterrupt:
        print("\nGoodbye!")


if __name__ == "__main__":
    main()
