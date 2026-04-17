import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionLayer(nn.Module):
    """Self-attention pooling over the time dimension."""
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # x: (batch, seq_len, hidden_dim)
        weights = self.attn(x)          # (batch, seq_len, 1)
        weights = torch.softmax(weights, dim=1)
        out = (x * weights).sum(dim=1)  # (batch, hidden_dim)
        return out


class TaxiDriverClassifier(nn.Module):
    """
    Hybrid CNN + Bi-LSTM + Attention classifier for 100-step trajectory sequences.

    Architecture:
      1. 1D CNN to extract local temporal patterns
      2. Bidirectional LSTM to capture long-range sequence dependencies
      3. Attention pooling over time steps
      4. Fully-connected head for classification
    """
    def __init__(self, input_dim, output_dim,
                 cnn_channels=64, lstm_hidden=128, lstm_layers=2,
                 dropout=0.3):
        super().__init__()

        # ---- CNN front-end ----
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=input_dim, out_channels=cnn_channels,
                      kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_channels),
            nn.ReLU(),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_channels),
            nn.ReLU(),
        )

        # ---- Bi-LSTM ----
        self.lstm = nn.LSTM(
            input_size=cnn_channels,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        lstm_out_dim = lstm_hidden * 2  # bidirectional

        # Attention 
        self.attention = AttentionLayer(lstm_out_dim)

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, output_dim),
        )

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, input_dim)  — e.g. (B, 100, 18)
        Returns:
            logits: (batch, output_dim)
        """
        # CNN expects (batch, channels, seq_len)
        x = x.permute(0, 2, 1)          # (B, input_dim, 100)
        x = self.cnn(x)                  # (B, cnn_channels, 100)
        x = x.permute(0, 2, 1)          # (B, 100, cnn_channels)

        # LSTM
        lstm_out, _ = self.lstm(x)       # (B, 100, lstm_hidden*2)

        # Attention pooling
        out = self.attention(lstm_out)   # (B, lstm_hidden*2)

        # Classification
        logits = self.classifier(out)    # (B, output_dim)
        return logits
