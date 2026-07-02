"""
BERT for Question Answering.

Wraps Hugging Face's BertForQuestionAnswering and adds a convenience
method for span extraction with no-answer support (SQuAD 2.0).
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
from transformers import BertForQuestionAnswering, BertConfig


class BertQA(nn.Module):
    """
    BERT fine-tuned for extractive question answering.

    The model outputs start and end logits over the input tokens.
    For SQuAD 2.0, a score of 0 (the [CLS] position) means "unanswerable".

    Architecture:
        BERT encoder → linear projection → (start_logits, end_logits) of shape [B, seq_len]
    """

    def __init__(self, model_name_or_path: str = "bert-base-uncased"):
        super().__init__()
        self.bert = BertForQuestionAnswering.from_pretrained(model_name_or_path)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
        start_positions: Optional[torch.Tensor] = None,
        end_positions: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            input_ids:       [B, seq_len]  token ids
            attention_mask:  [B, seq_len]  1 for real tokens, 0 for padding
            token_type_ids:  [B, seq_len]  0 for question, 1 for context
            start_positions: [B]           gold start index (training only)
            end_positions:   [B]           gold end index (training only)

        Returns:
            HuggingFace QuestionAnsweringModelOutput with:
                loss            (when positions provided)
                start_logits    [B, seq_len]
                end_logits      [B, seq_len]
        """
        return self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            start_positions=start_positions,
            end_positions=end_positions,
        )

    def predict_span(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
        null_score_diff_threshold: float = 0.0,
        max_answer_length: int = 30,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Predict the best answer span for each example in the batch.

        For SQuAD 2.0, the model can predict [CLS] as both start and end,
        which signals "no answer". We compare the best span score against
        the null (no-answer) score using `null_score_diff_threshold`.

        Returns:
            start_indices: [B]  predicted start token index
            end_indices:   [B]  predicted end token index
            na_probs:      [B]  estimated no-answer probability in [0, 1]
        """
        self.eval()
        with torch.no_grad():
            outputs = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
        start_logits = outputs.start_logits  # [B, L]
        end_logits = outputs.end_logits      # [B, L]

        batch_size, seq_len = start_logits.shape
        start_indices = torch.zeros(batch_size, dtype=torch.long)
        end_indices = torch.zeros(batch_size, dtype=torch.long)
        na_probs = torch.zeros(batch_size)

        for b in range(batch_size):
            s_log = start_logits[b]
            e_log = end_logits[b]

            # No-answer score is the sum of logits at position 0 ([CLS])
            null_score = s_log[0].item() + e_log[0].item()

            # Find best valid span (start <= end, length <= max_answer_length)
            best_score = -1e9
            best_start, best_end = 0, 0
            for start in range(1, seq_len):
                for end in range(start, min(start + max_answer_length, seq_len)):
                    score = s_log[start].item() + e_log[end].item()
                    if score > best_score:
                        best_score = score
                        best_start, best_end = start, end

            # Predict no-answer when null_score - best_score > threshold
            score_diff = null_score - best_score
            if score_diff > null_score_diff_threshold:
                start_indices[b] = 0
                end_indices[b] = 0
            else:
                start_indices[b] = best_start
                end_indices[b] = best_end

            # Convert score_diff to a rough probability via sigmoid
            na_probs[b] = torch.sigmoid(torch.tensor(score_diff)).item()

        return start_indices, end_indices, na_probs

    def save(self, output_dir: str):
        self.bert.save_pretrained(output_dir)

    @classmethod
    def load(cls, model_dir: str) -> "BertQA":
        instance = cls.__new__(cls)
        nn.Module.__init__(instance)
        instance.bert = BertForQuestionAnswering.from_pretrained(model_dir)
        return instance
