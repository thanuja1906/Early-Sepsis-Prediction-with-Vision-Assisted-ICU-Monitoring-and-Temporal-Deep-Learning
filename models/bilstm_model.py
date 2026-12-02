
import torch
import torch.nn as nn


class BiLSTMSepsisModel(nn.Module):

    def __init__(
        self,
        input_size=78,
        hidden_size=64,
        num_layers=2,
        dropout=0.3
    ):
        super(BiLSTMSepsisModel, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(
            hidden_size * 2,
            1
        )

    def forward(self, x):

        _, (hidden, cell) = self.lstm(x)

        # Final forward and backward hidden states
        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]

        # Combine both directions
        combined = torch.cat(
            (forward_hidden, backward_hidden),
            dim=1
        )

        combined = self.dropout(combined)

        output = self.fc(combined)

        return output.squeeze(1)
