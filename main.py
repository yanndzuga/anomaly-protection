import torch
import warnings

warnings.filterwarnings('ignore')

from preparation import load_and_preprocess_data, prepare_sequences_for_modeling
from LSTM import LSTMAutoencoder, train_autoencoder, calculate_anomaly_scores
from transformer import TransformerAutoencoder, train_transformer_autoencoder, \
    calculate_transformer_anomaly_scores
from evaluation import calculate_dynamic_threshold, evaluate_model_with_overlap


def run_pipeline():
    print("=" * 50)
    print(" PIPELINE DE RECHERCHE DOCTORALE - BAD NAUHEIM ")
    print("=" * 50)

    json_file = "bad_nauheim_data.json"

    df = load_and_preprocess_data(json_file)
    df_location = df[df['name'] == 'Innenstadt']

    if len(df_location) == 0:
        print("Erreur: Aucune donnée pour la localisation spécifiée.")
        return

    window_size = 24
    X_train, X_test, y_test, features = prepare_sequences_for_modeling(df_location, window_size=window_size)

    input_dim = len(features)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print("\n" + "=" * 50)
    print(f"Variables utilisées ({input_dim}) : {', '.join(features)}")
    print(f"Dimensions Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"Calculs exécutés sur : {device.upper()}")
    print("=" * 50 + "\n")

    # ==============================================================
    # EXPÉRIENCE 1 : LSTM AUTOENCODER
    # ==============================================================
    lstm_model = LSTMAutoencoder(input_dim=input_dim, hidden_dim=32, num_layers=1)
    lstm_model = train_autoencoder(lstm_model, X_train, epochs=20, batch_size=32, device=device)

    train_scores_lstm = calculate_anomaly_scores(lstm_model, X_train, device=device)
    # Remplacement par la nouvelle règle des 3 sigmas (plus besoin de passer le percentile)
    threshold_lstm = calculate_dynamic_threshold(train_scores_lstm)

    test_scores_lstm = calculate_anomaly_scores(lstm_model, X_test, device=device)
    print("\n>> RÉSULTATS ÉVALUATION LSTM :")
    eval_lstm = evaluate_model_with_overlap(y_test, test_scores_lstm, threshold_lstm)

    # ==============================================================
    # EXPÉRIENCE 2 : TRANSFORMER AUTOENCODER (SOTA)
    # ==============================================================
    transformer_model = TransformerAutoencoder(input_dim=input_dim, d_model=32, nhead=4, num_layers=2)
    transformer_model = train_transformer_autoencoder(transformer_model, X_train, epochs=20, batch_size=32,
                                                      device=device)

    train_scores_tf = calculate_transformer_anomaly_scores(transformer_model, X_train, device=device)
    threshold_tf = calculate_dynamic_threshold(train_scores_tf)

    test_scores_tf = calculate_transformer_anomaly_scores(transformer_model, X_test, device=device)
    print("\n>> RÉSULTATS ÉVALUATION TRANSFORMER :")
    eval_tf = evaluate_model_with_overlap(y_test, test_scores_tf, threshold_tf)

    # ==============================================================
    # CONCLUSION
    # ==============================================================
    print("=" * 50)
    print(" CONCLUSION DE L'EXPÉRIENCE ")
    print("=" * 50)
    if eval_tf['f1'] > eval_lstm['f1']:
        print("-> VICTOIRE DU TRANSFORMER.")
    elif eval_tf['f1'] < eval_lstm['f1']:
        print("-> VICTOIRE DU LSTM.")
    else:
        print("-> ÉGALITÉ.")


if __name__ == "__main__":
    run_pipeline()
