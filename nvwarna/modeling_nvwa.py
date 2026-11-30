# Nuwa-RNA model wrapper for sequence classification / regression heads.

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer, AutoConfig
from transformers.modeling_outputs import SequenceClassifierOutput
from torch.nn import CrossEntropyLoss, MSELoss, BCEWithLogitsLoss


class NvwaPooler(nn.Module):
    """Pooler layer matching RnaFmPooler: Linear + Tanh on CLS token."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.activation = nn.Tanh()

    def forward(self, hidden_states: Tensor) -> Tensor:
        first_token_tensor = hidden_states[:, 0]
        pooled_output = self.dense(first_token_tensor)
        pooled_output = self.activation(pooled_output)
        return pooled_output


class NvwaForSequenceClassification(nn.Module):
    """
    Nuwa-RNA model for sequence classification / regression tasks.

    This wrapper loads a pre-trained Nuwa-RNA encoder and adds a pooled head
    for downstream tasks such as CRISPR on-target prediction.
    """

    def __init__(
        self,
        model_name_or_path: str,
        num_labels: int = 1,
        problem_type: str = "regression",
        cache_dir: Optional[str] = None,
        trust_remote_code: bool = True,
        **kwargs
    ):
        super().__init__()
        self.num_labels = num_labels
        self.problem_type = problem_type

        # Load the config first
        self.config = AutoConfig.from_pretrained(
            model_name_or_path,
            cache_dir=cache_dir,
            trust_remote_code=trust_remote_code,
        )
        self.config.num_labels = num_labels
        self.config.problem_type = problem_type

        # Load the base model using AutoModelForMaskedLM
        base_model = AutoModelForMaskedLM.from_pretrained(
            model_name_or_path,
            cache_dir=cache_dir,
            trust_remote_code=trust_remote_code,
        )

        # Masked LM wrappers expose the encoder as `.bert` or `.model`;
        # fall back to the base model itself otherwise.
        if hasattr(base_model, 'bert'):
            self.encoder = base_model.bert
        elif hasattr(base_model, 'model'):
            self.encoder = base_model.model
        else:
            # If neither exists, try to use the base model directly
            self.encoder = base_model

        # Get hidden size from config
        self.hidden_size = self.config.hidden_size

        # Pooler layer (Linear + Tanh on CLS token) - matches RnaFmPooler
        self.pooler = NvwaPooler(self.hidden_size)

        # Classification head
        self.classifier = nn.Linear(self.hidden_size, num_labels)

        # Initialize weights
        self._init_weights(self.pooler)
        self._init_weights(self.classifier)

    def _init_weights(self, module):
        """Initialize the weights"""
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = True,
        **kwargs
    ) -> Union[Tuple[torch.Tensor], SequenceClassifierOutput]:
        """
        Forward pass for sequence classification.

        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            labels: Labels for computing loss
            output_attentions: Whether to output attention weights
            output_hidden_states: Whether to output hidden states
            return_dict: Whether to return a dict or tuple

        Returns:
            SequenceClassifierOutput or tuple containing loss and logits
        """
        # Forward through the encoder
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )

        # Get the last hidden state
        # Shape: (batch_size, seq_length, hidden_size)
        hidden_states = outputs.last_hidden_state

        # Pool using pooler (Linear + Tanh on CLS token) - matches RnaFmPooler
        pooled_output = self.pooler(hidden_states)

        # Classification
        logits = self.classifier(pooled_output)

        # Compute loss if labels provided
        loss = None
        if labels is not None:
            if self.problem_type == "regression":
                loss_fct = MSELoss()
                if self.num_labels == 1:
                    loss = loss_fct(logits.squeeze(), labels.squeeze())
                else:
                    loss = loss_fct(logits, labels)
            elif self.problem_type == "single_label_classification":
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            elif self.problem_type == "multi_label_classification":
                loss_fct = BCEWithLogitsLoss()
                loss = loss_fct(logits, labels)

        if not return_dict:
            output = (logits,)
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states if output_hidden_states else None,
            attentions=outputs.attentions if output_attentions else None,
        )

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        num_labels: int = 1,
        problem_type: str = "regression",
        cache_dir: Optional[str] = None,
        trust_remote_code: bool = True,
        **kwargs
    ):
        """
        Load a pre-trained NvwaForSequenceClassification model.

        Args:
            model_name_or_path: Path to the pre-trained model
            num_labels: Number of labels for classification
            problem_type: Type of problem (regression, single_label_classification, multi_label_classification)
            cache_dir: Directory to cache the model
            trust_remote_code: Whether to trust remote code
            **kwargs: Additional arguments

        Returns:
            NvwaForSequenceClassification instance
        """
        return cls(
            model_name_or_path=model_name_or_path,
            num_labels=num_labels,
            problem_type=problem_type,
            cache_dir=cache_dir,
            trust_remote_code=trust_remote_code,
            **kwargs
        )
