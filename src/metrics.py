"""
Official SQuAD 2.0 evaluation metrics: Exact Match and F1.

Adapted from the official SQuAD evaluation script by Rajpurkar et al.
"""

import collections
import json
import re
import string
from typing import Dict, List, Optional, Tuple

import numpy as np


def normalize_answer(s: str) -> str:
    """Lower, strip punctuation, articles, and extra whitespace."""
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def get_tokens(s: str) -> List[str]:
    if not s:
        return []
    return normalize_answer(s).split()


def compute_exact(a_gold: str, a_pred: str) -> int:
    return int(normalize_answer(a_gold) == normalize_answer(a_pred))


def compute_f1(a_gold: str, a_pred: str) -> float:
    gold_toks = get_tokens(a_gold)
    pred_toks = get_tokens(a_pred)
    common = collections.Counter(gold_toks) & collections.Counter(pred_toks)
    num_same = sum(common.values())
    if not gold_toks or not pred_toks:
        return int(gold_toks == pred_toks)
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return (2 * precision * recall) / (precision + recall)


def get_raw_scores(
    dataset: List[dict], preds: Dict[str, str]
) -> Tuple[Dict[str, float], Dict[str, float]]:
    exact_scores = {}
    f1_scores = {}
    for article in dataset:
        for p in article["paragraphs"]:
            for qa in p["qas"]:
                qid = qa["id"]
                gold_answers = [a["text"] for a in qa["answers"] if normalize_answer(a["text"])]
                if not gold_answers:
                    gold_answers = [""]
                if qid not in preds:
                    print(f"Missing prediction for {qid}")
                    continue
                a_pred = preds[qid]
                exact_scores[qid] = max(compute_exact(a, a_pred) for a in gold_answers)
                f1_scores[qid] = max(compute_f1(a, a_pred) for a in gold_answers)
    return exact_scores, f1_scores


def make_qid_to_has_ans(dataset: List[dict]) -> Dict[str, bool]:
    qid_to_has_ans = {}
    for article in dataset:
        for p in article["paragraphs"]:
            for qa in p["qas"]:
                qid_to_has_ans[qa["id"]] = bool(qa["answers"])
    return qid_to_has_ans


def apply_no_ans_threshold(
    scores: Dict[str, float],
    na_probs: Dict[str, float],
    qid_to_has_ans: Dict[str, bool],
    na_prob_thresh: float,
) -> Dict[str, float]:
    new_scores = {}
    for qid, s in scores.items():
        pred_na = na_probs[qid] > na_prob_thresh
        new_scores[qid] = float(not qid_to_has_ans[qid]) if pred_na else s
    return new_scores


def make_eval_dict(
    exact_scores: Dict[str, float],
    f1_scores: Dict[str, float],
    qid_list: Optional[List[str]] = None,
) -> collections.OrderedDict:
    if qid_list is None:
        total = len(exact_scores)
        return collections.OrderedDict(
            [
                ("exact", 100.0 * sum(exact_scores.values()) / total),
                ("f1", 100.0 * sum(f1_scores.values()) / total),
                ("total", total),
            ]
        )
    total = len(qid_list)
    return collections.OrderedDict(
        [
            ("exact", 100.0 * sum(exact_scores[k] for k in qid_list) / total),
            ("f1", 100.0 * sum(f1_scores[k] for k in qid_list) / total),
            ("total", total),
        ]
    )


def find_best_thresh(
    preds: Dict[str, str],
    scores: Dict[str, float],
    na_probs: Dict[str, float],
    qid_to_has_ans: Dict[str, bool],
) -> Tuple[float, float]:
    num_no_ans = sum(1 for k in qid_to_has_ans if not qid_to_has_ans[k])
    cur_score = num_no_ans
    best_score = cur_score
    best_thresh = 0.0
    for qid in sorted(na_probs, key=lambda k: na_probs[k]):
        if qid not in scores:
            continue
        diff = scores[qid] if qid_to_has_ans[qid] else (-1 if preds[qid] else 0)
        cur_score += diff
        if cur_score > best_score:
            best_score = cur_score
            best_thresh = na_probs[qid]
    return 100.0 * best_score / len(scores), best_thresh


def evaluate_squad(
    data_file: str,
    predictions: Dict[str, str],
    na_probs: Optional[Dict[str, float]] = None,
    na_prob_thresh: float = 1.0,
) -> dict:
    """
    Compute SQuAD 2.0 EM and F1 scores.

    Args:
        data_file: Path to the SQuAD JSON file (dev-v2.0.json).
        predictions: Dict mapping question IDs to predicted answer strings.
                     Use "" for predicted unanswerable questions.
        na_probs: Optional dict mapping question IDs to no-answer probability.
                  If provided, used to find the optimal no-answer threshold.
        na_prob_thresh: Threshold above which questions are predicted unanswerable.

    Returns:
        Dict with keys: exact, f1, total, HasAns_exact, HasAns_f1, NoAns_exact, NoAns_f1
    """
    with open(data_file, encoding="utf-8") as f:
        dataset = json.load(f)["data"]

    if na_probs is None:
        na_probs = {k: 0.0 for k in predictions}

    qid_to_has_ans = make_qid_to_has_ans(dataset)
    has_ans_qids = [k for k, v in qid_to_has_ans.items() if v]
    no_ans_qids = [k for k, v in qid_to_has_ans.items() if not v]

    exact_raw, f1_raw = get_raw_scores(dataset, predictions)
    exact_thresh = apply_no_ans_threshold(exact_raw, na_probs, qid_to_has_ans, na_prob_thresh)
    f1_thresh = apply_no_ans_threshold(f1_raw, na_probs, qid_to_has_ans, na_prob_thresh)

    out_eval = dict(make_eval_dict(exact_thresh, f1_thresh))
    if has_ans_qids:
        has_ans_eval = make_eval_dict(exact_thresh, f1_thresh, qid_list=has_ans_qids)
        out_eval.update({f"HasAns_{k}": v for k, v in has_ans_eval.items()})
    if no_ans_qids:
        no_ans_eval = make_eval_dict(exact_thresh, f1_thresh, qid_list=no_ans_qids)
        out_eval.update({f"NoAns_{k}": v for k, v in no_ans_eval.items()})

    if na_probs:
        best_exact, exact_thresh_val = find_best_thresh(predictions, exact_raw, na_probs, qid_to_has_ans)
        best_f1, f1_thresh_val = find_best_thresh(predictions, f1_raw, na_probs, qid_to_has_ans)
        out_eval["best_exact"] = best_exact
        out_eval["best_exact_thresh"] = exact_thresh_val
        out_eval["best_f1"] = best_f1
        out_eval["best_f1_thresh"] = f1_thresh_val

    return out_eval
