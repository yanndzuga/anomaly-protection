import torch
import torch.nn as nn
import math
import numpy as np
from torch.utils.data import DataLoader, TensorDataset


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return x


class TransformerAutoencoder(nn.Module):
    def __init__(self, input_dim, d_model=32, nhead=4, num_layers=2, dropout=0.1):
        super(TransformerAutoencoder, self).__init__()

        self.project_up = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        decoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True
        )
        self.transformer_decoder = nn.TransformerEncoder(decoder_layer, num_layers=num_layers)

        self.project_down = nn.Linear(d_model, input_dim)

    def forward(self, x):
        # Projection et Position
        x_emb = self.project_up(x) * math.sqrt(self.project_up.out_features)
        x_emb = self.pos_encoder(x_emb)

        # Encodage
        encoded = self.transformer_encoder(x_emb)

        # Décodage
        decoded = self.transformer_decoder(encoded)

        # Reconstruction
        reconstruction = self.project_down(decoded)
        return reconstruction


def train_transformer_autoencoder(model, X_train, epochs=20, batch_size=32, lr=1e-4, device='cpu'):
    print(f"--- Entraînement Transformer sur {device} ---")
    model.to(device)

    tensor_x = torch.tensor(X_train, dtype=torch.float32)
    dataset = TensorDataset(tensor_x, tensor_x)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.SmoothL1Loss()

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_x, _ in dataloader:
            batch_x = batch_x.to(device)

            optimizer.zero_grad()
            reconstruction = model(batch_x)
            loss = criterion(reconstruction, batch_x)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch [{epoch + 1}/{epochs}] | Loss: {avg_loss:.6f}")

    return model


def calculate_transformer_anomaly_scores(model, X_data, device='cpu'):
    model.eval()
    tensor_x = torch.tensor(X_data, dtype=torch.float32).to(device)
    with torch.no_grad():
        reconstruction = model(tensor_x)

    errors = torch.abs(tensor_x - reconstruction).cpu().numpy()
    anomaly_scores = np.mean(errors, axis=(1, 2))
    return anomaly_scores