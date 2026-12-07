import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset


class LSTMAutoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=16, num_layers=1):
        """
        Architecture d'Autoencodeur basée sur des LSTM.
        Adaptée pour recevoir N variables en entrée.
        """
        super(LSTMAutoencoder, self).__init__()
        self.hidden_dim = hidden_dim
        self.input_dim = input_dim

        # ENCODEUR
        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )

        # DÉCODEUR
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )

        # Projection finale vers les features d'origine
        self.output_layer = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        batch_size, seq_len, _ = x.size()

        # Encodage
        _, (h_n, _) = self.encoder(x)
        last_hidden = h_n[-1]

        # Répétition du vecteur latent
        hidden_repeated = last_hidden.unsqueeze(1).repeat(1, seq_len, 1)

        # Décodage
        decoder_out, _ = self.decoder(hidden_repeated)

        # Reconstruction
        reconstruction = self.output_layer(decoder_out)

        return reconstruction


def train_autoencoder(model, X_train, epochs=20, batch_size=32, lr=1e-3, device='cpu'):
    print(f"--- Entraînement LSTM sur {device} ---")
    model.to(device)

    tensor_x = torch.tensor(X_train, dtype=torch.float32)
    dataset = TensorDataset(tensor_x, tensor_x)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.SmoothL1Loss()  # Huber Loss

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_x, _ in dataloader:
            batch_x = batch_x.to(device)

            optimizer.zero_grad()
            reconstruction = model(batch_x)
            loss = criterion(reconstruction, batch_x)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch [{epoch + 1}/{epochs}] | Loss: {avg_loss:.6f}")

    return model


def calculate_anomaly_scores(model, X_data, device='cpu'):
    model.eval()
    tensor_x = torch.tensor(X_data, dtype=torch.float32).to(device)

    with torch.no_grad():
        reconstruction = model(tensor_x)

    # Erreur absolue (MAE) sur chaque fenêtre
    errors = torch.abs(tensor_x - reconstruction).cpu().numpy()
    anomaly_scores = np.mean(errors, axis=(1, 2))

    return anomaly_scores