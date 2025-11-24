import torch.nn as nn
import torch

class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, k, s=1, p=None):
        super().__init__()
        if p is None: p = k//2
        self.dw = nn.Conv1d(in_ch, in_ch, k, stride=s, padding=p, groups=in_ch, bias=False)
        self.pw = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.SiLU()

    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        x = self.bn(x)
        return self.act(x)

class TinySleepNetV2(nn.Module):
    def __init__(self, n_classes=5, lstm_hidden=128, lstm_layers=1):
        super().__init__()

        self.block1 = DepthwiseSeparableConv1d(1, 32, k=11, s=2)
        self.block2 = DepthwiseSeparableConv1d(32, 64, k=9,  s=2)
        self.block3 = DepthwiseSeparableConv1d(64,128, k=7,  s=2)
        self.block4 = DepthwiseSeparableConv1d(128,128, k=7,  s=1)

        self.drop = nn.Dropout(0.3)

        self.bi_lstm = nn.LSTM(
            input_size=128,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            bidirectional=True,
            batch_first=True
        )

        self.head = nn.Sequential(
            nn.Linear(2*lstm_hidden, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, n_classes)
        )

    def forward(self, x):   # x: (B,1,3000)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        x = self.drop(x)
        x = x.transpose(1,2)       # (B,T,C)
        lstm_out,_ = self.bi_lstm(x)
        pooled = lstm_out.mean(dim=1)

        return self.head(pooled)
