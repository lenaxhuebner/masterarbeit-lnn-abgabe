import torch
# ncps liefert eine dokumentierte PyTorch-Implementierung von CfC/LTC-Modellen.
from ncps.torch import CfCCell, WiredCfCCell
from ncps.wirings import AutoNCP
from torch import nn


class CfCClassifier(nn.Module):
    """Closed-form Continuous-time model for toy HAR classification.

    This wrapper keeps the interface identical to our other classifiers:
    it receives sensor sequences and delta times, and returns class logits.
    """

    def __init__(
        self,
        input_size: int = 6,
        hidden_size: int = 64,
        num_classes: int = 6,
        num_layers: int = 1,
        activation: str = "lecun_tanh",
        mode: str = "default",
        backbone_units: int = 128,
        backbone_layers: int = 1,
        aggregation: str = "last",
        classifier_hidden_size: int | None = None,
        classifier_dropout: float = 0.0,
    ) -> None:
        super().__init__()

        if num_layers <= 0:
            raise ValueError("num_layers must be greater than 0")
        if backbone_layers < 0:
            raise ValueError("backbone_layers must not be negative")
        if backbone_layers > 0 and backbone_units <= 0:
            raise ValueError(
                "backbone_units must be positive when a backbone is used"
            )
        supported_aggregations = (
            "last",
            "attention",
            "last_attention",
            "last_attention_max_std",
            "last_attention_max_attention_std",
        )
        if aggregation not in supported_aggregations:
            raise ValueError(
                f"aggregation must be one of {supported_aggregations}"
            )
        if not 0.0 <= classifier_dropout < 1.0:
            raise ValueError("classifier_dropout must be in [0, 1)")

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.backbone_units = backbone_units
        self.backbone_layers = backbone_layers
        self.aggregation = aggregation

        # Wir verwenden bewusst CfC-Zellen und laufen selbst durch
        # die Sequenz. So bleibt sichtbar, an welcher Stelle delta_t eingeht.
        self.cells = nn.ModuleList(
            [
                CfCCell(
                    input_size=input_size if layer_idx == 0 else hidden_size,
                    hidden_size=hidden_size,
                    mode=mode,
                    backbone_activation=activation,
                    backbone_units=backbone_units,
                    backbone_layers=backbone_layers,
                )
                for layer_idx in range(num_layers)
            ]
        )
        self.attention = (
            None if aggregation == "last" else nn.Linear(hidden_size, 1)
        )
        summary_parts = {
            "last": 1,
            "attention": 1,
            "last_attention": 2,
            "last_attention_max_std": 4,
            "last_attention_max_attention_std": 4,
        }[aggregation]
        classifier_input_size = summary_parts * hidden_size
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
        """Apply the same masked sequence aggregation as the LSTM model."""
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
            variance = (
                (outputs - mean.unsqueeze(1)).square()
                * expanded_mask.to(outputs.dtype)
            ).sum(dim=1) / divisor
        standard_deviation = torch.sqrt(variance + 1e-8)
        return torch.cat(
            (last_hidden, attentive, maximum, standard_deviation), dim=1
        )

    def forward(
        self,
        signals: torch.Tensor,
        delta_times: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # signals: (batch_size, seq_len, input_size)
        # delta_times: (batch_size, seq_len)
        #
        batch_size, seq_len, _ = signals.shape
        hidden_states = [
            signals.new_zeros(batch_size, self.hidden_size)
            for _ in range(self.num_layers)
        ]
        if lengths is None:
            # Alte Aufrufe ohne lengths behandeln weiterhin jeden Zeitschritt
            # als echte Messung.
            lengths = torch.full(
                (batch_size,),
                seq_len,
                dtype=torch.long,
                device=signals.device,
            )
        else:
            lengths = lengths.to(device=signals.device, dtype=torch.long)
            if torch.any(lengths <= 0) or torch.any(lengths > seq_len):
                raise ValueError("lengths must be between 1 and the sequence length")

        sequence_outputs = [] if self.aggregation != "last" else None

        for step_idx in range(seq_len):
            # Fuer jedes Signal im Batch wird einzeln geprueft, ob step_idx noch
            # innerhalb seiner echten Sequenzlaenge liegt.
            valid_step = (step_idx < lengths).unsqueeze(-1)
            # CfCCell erwartet den Zeitschritt als Spaltenvektor (batch_size, 1).
            elapsed_time = delta_times[:, step_idx].unsqueeze(-1)
            layer_input = signals[:, step_idx]
            for layer_idx, cell in enumerate(self.cells):
                previous_hidden = hidden_states[layer_idx]
                layer_output, candidate_hidden = cell(
                    input=layer_input,
                    hx=previous_hidden,
                    ts=elapsed_time,
                )
                hidden_states[layer_idx] = torch.where(
                    # Bei Padding bleibt der vorherige Zustand unveraendert.
                    valid_step,
                    candidate_hidden,
                    previous_hidden,
                )
                layer_input = torch.where(
                    valid_step,
                    layer_output,
                    hidden_states[layer_idx],
                )

            if sequence_outputs is not None:
                sequence_outputs.append(hidden_states[-1])

        last_hidden = hidden_states[-1]
        if sequence_outputs is None:
            return self.classifier(last_hidden)
        outputs = torch.stack(sequence_outputs, dim=1)
        summary = self._summarize_sequence(outputs, last_hidden, lengths)
        return self.classifier(summary)


class AutoNCPCfCClassifier(nn.Module):
    """CfC classifier with an automatically generated NCP wiring.

    In contrast to CfCClassifier, this model does not use a dense hidden state.
    AutoNCP splits the units into inter, command and motor neurons and creates
    a sparse, structured wiring between them.
    """

    def __init__(
        self,
        input_size: int = 6,
        hidden_size: int = 64,
        num_classes: int = 6,
        sparsity_level: float = 0.2,
        wiring_seed: int = 22222,
        mode: str = "default",
    ) -> None:
        super().__init__()

        if hidden_size <= num_classes + 2:
            raise ValueError("hidden_size must be larger than num_classes + 2")

        self.hidden_size = hidden_size
        self.sparsity_level = sparsity_level
        self.wiring_seed = wiring_seed

        # AutoNCP erzeugt eine sparsame NCP-Struktur. Die Motorneuronen bilden
        # direkt die sechs Klassenlogits, daher ist kein weiterer Classifier noetig.
        wiring = AutoNCP(
            units=hidden_size,
            output_size=num_classes,
            sparsity_level=sparsity_level,
            seed=wiring_seed,
        )
        self.cfc_cell = WiredCfCCell(
            input_size=input_size,
            wiring=wiring,
            mode=mode,
        )

    def forward(
        self,
        signals: torch.Tensor,
        delta_times: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # signals: (batch_size, seq_len, input_size)
        # delta_times: (batch_size, seq_len)
        batch_size, seq_len, _ = signals.shape
        hidden_state = signals.new_zeros(batch_size, self.hidden_size)
        logits = signals.new_zeros(batch_size, self.cfc_cell.output_size)
        if lengths is None:
            lengths = torch.full(
                (batch_size,),
                seq_len,
                dtype=torch.long,
                device=signals.device,
            )

        for step_idx in range(seq_len):
            # valid_step ist True fuer echte Messpunkte und False fuer Padding.
            valid_step = (step_idx < lengths).unsqueeze(-1)
            elapsed_time = delta_times[:, step_idx].unsqueeze(-1)
            candidate_logits, candidate_hidden = self.cfc_cell(
                input=signals[:, step_idx],
                hx=hidden_state,
                timespans=elapsed_time,
            )
            # Kandidatenzustand und Logits werden nur bei echten Messpunkten
            # uebernommen. Nach dem Signalende bleiben beide unveraendert.
            hidden_state = torch.where(valid_step, candidate_hidden, hidden_state)
            logits = torch.where(valid_step, candidate_logits, logits)

        return logits
