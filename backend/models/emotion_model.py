# backend/models/emotion_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class EmotionModelCNNLSTM(nn.Module):
    """
    EXACT architecture matching emotional_CNN_LSTM_Attn_best.pth.
    """

    def __init__(self, in_channels=3, num_classes=2):
        super().__init__()

        # Small receptive field CNN
        self.cnn_small = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )

        # Large receptive field CNN
        self.cnn_large = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )

        # LSTM: input = 256 (128 +128), hidden=128, bidirectional=True
        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        # Attention fc: 256 → 1
        self.attention_fc = nn.Linear(256, 1)

        # Classifier: dropout + linear
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # x = (B,T,C)
        x = x.permute(0,2,1)  # → B,C,T

        small = self.cnn_small(x)
        large = self.cnn_large(x)

        out = torch.cat([small, large], dim=1)  # B,256,T
        out = out.permute(0,2,1)  # B,T,256

        lstm_out, _ = self.lstm(out)  # B,T,256

        # Attention
        attn_weights = torch.softmax(self.attention_fc(lstm_out), dim=1)  # B,T,1
        attn_out = torch.sum(lstm_out * attn_weights, dim=1)             # B,256

        return self.classifier(attn_out)
