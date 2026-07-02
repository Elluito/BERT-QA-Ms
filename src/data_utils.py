"""
SQuAD 2.0 data loading and preprocessing utilities.

SQuAD 2.0 extends SQuAD 1.1 with unanswerable questions. Each example may have
an empty answers list, meaning the question cannot be answered from the context.
The model must learn to predict a special "no-answer" token in those cases.
"""

import collections
import json
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerFast


@dataclass
class SquadExample:
    qas_id: str
    question_text: str
    context_text: str
    answer_text: Optional[str]
    start_position_character: Optional[int]
    is_impossible: bool
    answers: List[dict]


@dataclass
class SquadFeature:
    input_ids: List[int]
    attention_mask: List[int]
    token_type_ids: List[int]
    start_position: int
    end_position: int
    is_impossible: bool
    qas_id: str
    token_to_orig_map: dict
    example_index: int
    unique_id: int


def read_squad_examples(data_file: str, is_training: bool) -> List[SquadExample]:
    """Read a SQuAD JSON file and return a list of SquadExample objects."""
    with open(data_file, "r", encoding="utf-8") as f:
        data = json.load(f)["data"]

    examples = []
    for article in data:
        for paragraph in article["paragraphs"]:
            context = paragraph["context"]
            for qa in paragraph["qas"]:
                qas_id = qa["id"]
                question = qa["question"]
                is_impossible = qa.get("is_impossible", False)
                answers = qa.get("answers", [])

                if is_training:
                    if is_impossible or len(answers) == 0:
                        examples.append(
                            SquadExample(
                                qas_id=qas_id,
                                question_text=question,
                                context_text=context,
                                answer_text=None,
                                start_position_character=None,
                                is_impossible=True,
                                answers=[],
                            )
                        )
                    else:
                        answer = answers[0]
                        examples.append(
                            SquadExample(
                                qas_id=qas_id,
                                question_text=question,
                                context_text=context,
                                answer_text=answer["text"],
                                start_position_character=answer["answer_start"],
                                is_impossible=False,
                                answers=answers,
                            )
                        )
                else:
                    examples.append(
                        SquadExample(
                            qas_id=qas_id,
                            question_text=question,
                            context_text=context,
                            answer_text=answers[0]["text"] if answers else None,
                            start_position_character=answers[0]["answer_start"] if answers else None,
                            is_impossible=is_impossible,
                            answers=answers,
                        )
                    )
    return examples


def convert_examples_to_features(
    examples: List[SquadExample],
    tokenizer: PreTrainedTokenizerFast,
    max_seq_length: int = 384,
    doc_stride: int = 128,
    max_query_length: int = 64,
    is_training: bool = True,
) -> List[SquadFeature]:
    """
    Convert SquadExamples to SquadFeatures using a sliding-window approach.

    Long contexts are split into overlapping chunks of size max_seq_length.
    Each chunk overlaps the previous one by doc_stride tokens to avoid
    losing answer spans at chunk boundaries.
    """
    unique_id = 1000000000
    features = []

    for example_index, example in enumerate(examples):
        query_tokens = tokenizer.tokenize(example.question_text)
        if len(query_tokens) > max_query_length:
            query_tokens = query_tokens[:max_query_length]

        # Map tokens back to character spans in the original context
        tok_to_orig_index = []
        orig_to_tok_index = []
        all_doc_tokens = []

        for i, word in enumerate(example.context_text.split()):
            orig_to_tok_index.append(len(all_doc_tokens))
            sub_tokens = tokenizer.tokenize(word)
            for sub_token in sub_tokens:
                tok_to_orig_index.append(i)
                all_doc_tokens.append(sub_token)

        # Find token positions of the answer span
        tok_start_position = None
        tok_end_position = None
        if is_training and not example.is_impossible:
            char_start = example.start_position_character
            answer_length = len(example.answer_text)
            char_end = char_start + answer_length - 1
            # Map character positions to word positions
            words = example.context_text.split()
            char_pos = 0
            start_word = 0
            end_word = len(words) - 1
            for wi, word in enumerate(words):
                if char_pos <= char_start <= char_pos + len(word):
                    start_word = wi
                if char_pos <= char_end <= char_pos + len(word):
                    end_word = wi
                    break
                char_pos += len(word) + 1  # +1 for space
            tok_start_position = orig_to_tok_index[start_word]
            if end_word < len(words) - 1:
                tok_end_position = orig_to_tok_index[end_word + 1] - 1
            else:
                tok_end_position = len(all_doc_tokens) - 1

        # [CLS] query [SEP] context [SEP]
        max_tokens_for_doc = max_seq_length - len(query_tokens) - 3

        # Sliding window over the document tokens
        _DocSpan = collections.namedtuple("DocSpan", ["start", "length"])
        doc_spans = []
        start_offset = 0
        while start_offset < len(all_doc_tokens):
            length = min(max_tokens_for_doc, len(all_doc_tokens) - start_offset)
            doc_spans.append(_DocSpan(start=start_offset, length=length))
            if start_offset + length == len(all_doc_tokens):
                break
            start_offset += min(length, doc_stride)

        for doc_span in doc_spans:
            token_to_orig_map = {}
            tokens = []
            token_type_ids = []

            tokens.append("[CLS]")
            token_type_ids.append(0)
            for token in query_tokens:
                tokens.append(token)
                token_type_ids.append(0)
            tokens.append("[SEP]")
            token_type_ids.append(0)

            for i in range(doc_span.length):
                split_token_index = doc_span.start + i
                token_to_orig_map[len(tokens)] = tok_to_orig_index[split_token_index]
                tokens.append(all_doc_tokens[split_token_index])
                token_type_ids.append(1)
            tokens.append("[SEP]")
            token_type_ids.append(1)

            input_ids = tokenizer.convert_tokens_to_ids(tokens)
            attention_mask = [1] * len(input_ids)

            # Pad to max_seq_length
            padding_length = max_seq_length - len(input_ids)
            input_ids += [tokenizer.pad_token_id] * padding_length
            attention_mask += [0] * padding_length
            token_type_ids += [0] * padding_length

            assert len(input_ids) == max_seq_length
            assert len(attention_mask) == max_seq_length
            assert len(token_type_ids) == max_seq_length

            # Determine start/end positions within this span
            start_position = 0
            end_position = 0

            if is_training:
                if example.is_impossible:
                    start_position = 0  # [CLS] token
                    end_position = 0
                else:
                    # Check if the answer is fully within this document span
                    doc_start = doc_span.start
                    doc_end = doc_span.start + doc_span.length - 1
                    if tok_start_position >= doc_start and tok_end_position <= doc_end:
                        doc_offset = len(query_tokens) + 2  # [CLS] + query + [SEP]
                        start_position = tok_start_position - doc_start + doc_offset
                        end_position = tok_end_position - doc_start + doc_offset
                    else:
                        # Answer not in this span — treat as unanswerable
                        start_position = 0
                        end_position = 0

            features.append(
                SquadFeature(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    start_position=start_position,
                    end_position=end_position,
                    is_impossible=example.is_impossible,
                    qas_id=example.qas_id,
                    token_to_orig_map=token_to_orig_map,
                    example_index=example_index,
                    unique_id=unique_id,
                )
            )
            unique_id += 1

    return features


class SquadDataset(Dataset):
    """PyTorch Dataset wrapping a list of SquadFeatures."""

    def __init__(self, features: List[SquadFeature]):
        self.features = features

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        f = self.features[idx]
        return {
            "input_ids": torch.tensor(f.input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(f.attention_mask, dtype=torch.long),
            "token_type_ids": torch.tensor(f.token_type_ids, dtype=torch.long),
            "start_positions": torch.tensor(f.start_position, dtype=torch.long),
            "end_positions": torch.tensor(f.end_position, dtype=torch.long),
        }


def load_and_cache_features(
    data_file: str,
    tokenizer: PreTrainedTokenizerFast,
    max_seq_length: int,
    doc_stride: int,
    max_query_length: int,
    is_training: bool,
    cache_dir: str = "data/cache",
) -> Tuple[List[SquadExample], List[SquadFeature]]:
    """Load examples and features, using a cache to avoid recomputation."""
    os.makedirs(cache_dir, exist_ok=True)
    split = "train" if is_training else "dev"
    cache_file = os.path.join(
        cache_dir,
        f"cached_{split}_{tokenizer.__class__.__name__}_{max_seq_length}",
    )

    if os.path.exists(cache_file):
        print(f"Loading features from cache: {cache_file}")
        cached = torch.load(cache_file)
        return cached["examples"], cached["features"]

    print(f"Reading examples from {data_file}")
    examples = read_squad_examples(data_file, is_training=is_training)

    print(f"Converting {len(examples)} examples to features...")
    features = convert_examples_to_features(
        examples,
        tokenizer,
        max_seq_length=max_seq_length,
        doc_stride=doc_stride,
        max_query_length=max_query_length,
        is_training=is_training,
    )

    torch.save({"examples": examples, "features": features}, cache_file)
    print(f"Saved features to cache: {cache_file}")
    return examples, features
