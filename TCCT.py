import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(np.log(10000.0)/d_model))
        pe[:, 0::2] = torch.sin(position*div_term)
        pe[:, 1::2] = torch.cos(position*div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class TCCT(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=64, nhead=4, num_layers=2, output_dim=3):
        super().__init__()
        self.temporal_enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=input_dim, nhead=nhead, dim_feedforward=hidden_dim),
            num_layers=num_layers
        )
        self.channel_enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=input_dim, nhead=nhead, dim_feedforward=hidden_dim),
            num_layers=num_layers
        )
        self.temporal_pe = PositionalEncoding(input_dim)
        self.channel_pe = PositionalEncoding(input_dim)
        self.gate = nn.Parameter(torch.tensor(0.5))
        self.fc = nn.Linear(input_dim*2, output_dim)

    def forward(self, x):
        # x: (batch, time, features)
        temp_feat = self.temporal_enc(self.temporal_pe(x))
        chan_feat = self.channel_enc(self.channel_pe(x.transpose(1,2))).transpose(1,2)
        fused = self.gate*temp_feat + (1-self.gate)*chan_feat
        out = self.fc(fused)
        return out