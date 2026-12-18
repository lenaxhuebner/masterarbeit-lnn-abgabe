import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class LSTMClassifier(nn.Module):
    """LSTM baseline for classification of multivariate sensor sequences."""

    def __init__(
        self,
        input_size: int = 6,
        hidden_size: int = 32,
        num_classes: int = 6,
        num_layers: int = 2,
        dropout: float = 0.0,
        activation: str = "lstm_internal",
        aggregation: str = "last",
        classifier_hidden_size: int | None = None,
        classifier_dropout: float = 0.0,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        if num_layers <= 0:
            raise ValueError("num_layers must be greater than 0")
        if aggregation not in (
            "last",
            "attention",
            "last_attention",
            "last_attention_max_std",
            "last_attention_max_attention_std",
        ):
            raise ValueError(
                "aggregation must be 'last', 'attention', 'last_attention', "
                "'last_attention_max_std', or "
                "'last_attention_max_attention_std'"
            )
        if not 0.0 <= classifier_dropout < 1.0:
            raise ValueError("classifier_dropout must be in [0, 1)")

        # Das LSTM verwendet intern feste Gate-Aktivierungen. activation wird
        # nur fuer die gemeinsame Experiment-Schnittstelle gespeichert.
        self.activation = activation
        self.aggregation = aggregation
        self.bidirectional = bidirectional
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.num_directions = 2 if bidirectional else 1
        self.representation_size = hidden_size * self.num_directions
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        self.attention = (
            None
            if aggregation == "last"
            else nn.Linear(self.representation_size, 1)
        )
        summary_parts = {
            "last": 1,
            "attention": 1,
            "last_attention": 2,
            "last_attention_max_std": 4,
            "last_attention_max_attention_std": 4,
        }[aggregation]
        classifier_input_size = summary_parts * self.representation_size
        if classifier_hidden_size is None:
            self.classifier = nn.Linear(classifier_input_size, num_classes)
        else:
            if classifier_hidden_size <= 0:
                raise ValueError("classifier_hidden_size must be greater than 0")
            self.classifier = nn.Sequential(
                nn.Linear(classifier_input_size, classifier_hidden_size),
                nn.GELU(),
                nn.Dropout(classifier_dropout),
                nn.Linear(classifier_hidden_size, num_classes),
            )

    def _summarize_sequence(
        self,
        outputs: torch.Tensor,
        last_hidden: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Combine final, attentive, maximum, and dispersion summaries."""
        if self.attention is None:
            raise RuntimeError("attention is unavailable for last-state aggregation")

        step_indices = torch.arange(outputs.shape[1], device=outputs.device)
        valid_steps = step_indices.unsqueeze(0) < lengths.unsqueeze(1)
        expanded_mask = valid_steps.unsqueeze(-1)

        attention_logits = self.attention(outputs).squeeze(-1)
        attention_logits = attention_logits.masked_fill(~valid_steps, -torch.inf)
        attention_weights = torch.softmax(attention_logits, dim=1)
        attentive = torch.sum(outputs * attention_weights.unsqueeze(-1), dim=1)

        if self.aggregation == "attention":
            return attentive
        if self.aggregation == "last_attention":
            return torch.cat((last_hidden, attentive), dim=1)

        maximum = outputs.masked_fill(~expanded_mask, -torch.inf).amax(dim=1)
        if self.aggregation == "last_attention_max_attention_std":
            # Fuer Mittelwert und Streuung gelten dieselben gelernten Gewichte.
            # Zeitpunkte mit hoher Attention beeinflussen damit beide Statistiken
            # staerker; Padding besitzt durch das Maskieren exakt Gewicht null.
            mean = attentive
            variance = torch.sum(
                attention_weights.unsqueeze(-1)
                * (outputs - mean.unsqueeze(1)).square(),
                dim=1,
            )
        else:
            valid_outputs = outputs * expanded_mask.to(outputs.dtype)
            divisor = lengths.to(outputs.dtype).unsqueeze(1)
            mean = valid_outputs.sum(dim=1) / divisor
            squared_deviations = (outputs - mean.unsqueeze(1)).square()
            variance = (
                squared_deviations * expanded_mask.to(outputs.dtype)
            ).sum(dim=1) / divisor
        standard_deviation = torch.sqrt(variance + 1e-8)

        return torch.cat(
            (last_hidden, attentive, maximum, standard_deviation), dim=1
        )

    def forward(
        self,
        signals: torch.Tensor,
        delta_times: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Das klassische LSTM nutzt die Reihenfolge der Messungen, aber keine
        # expliziten Zeitabstaende zwischen ihnen.
        del delta_times

        if lengths is None:
            effective_lengths = torch.full(
                (signals.shape[0],),
                signals.shape[1],
                dtype=torch.long,
                device=signals.device,
            )
        else:
            effective_lengths = lengths.to(device=signals.device, dtype=torch.long)
            if torch.any(effective_lengths <= 0) or torch.any(
                effective_lengths > signals.shape[1]
            ):
                raise ValueError("lengths must be between 1 and the padded sequence length")

        lstm_input = signals
        if lengths is not None:
            # Nur die ersten lengths[i] Messpunkte eines Signals werden an das
            # LSTM uebergeben. Aufgefuellte Werte beeinflussen das Modell nicht.
            lstm_input = pack_padded_sequence(
                signals,
                lengths.detach().cpu(),
                batch_first=True,
                enforce_sorted=False,
            )

        outputs, (hidden, _) = self.lstm(lstm_input)
        if self.bidirectional:
            # hidden enthaelt pro Schicht abwechselnd Vorwaerts- und
            # Rueckwaertszustand. Fuer die letzte Schicht werden beide
            # Richtungen zu einer gemeinsamen Darstellung verbunden.
            hidden_by_layer = hidden.reshape(
                self.num_layers,
                self.num_directions,
                hidden.shape[1],
                self.hidden_size,
            )
            last_hidden = torch.cat(
                (hidden_by_layer[-1, 0], hidden_by_layer[-1, 1]),
                dim=1,
            )
        else:
            last_hidden = hidden[-1]
        if self.aggregation == "last":
            return self.classifier(last_hidden)

        if lengths is not None:
            outputs, _ = pad_packed_sequence(
                outputs,
                batch_first=True,
                total_length=signals.shape[1],
            )
        summary = self._summarize_sequence(
            outputs,
            last_hidden,
            effective_lengths,
        )
        return self.classifier(summary)
