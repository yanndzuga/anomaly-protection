import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score


def calculate_dynamic_threshold(train_anomaly_scores):
    """
    Règle des 3 Sigmas (Méthodologie Statistique SOTA)
    On assume que les données d'entraînement sont normales.
    Tout ce qui dépasse Moyenne + 3*Ecart-Type est une anomalie.
    """
    mu = np.mean(train_anomaly_scores)
    sigma = np.std(train_anomaly_scores)
    threshold = mu + (3 * sigma)

    print(f"-> Seuil dynamique calculé (Mu + 3 Sigma) : {threshold:.4f}")
    return threshold


def evaluate_model_with_overlap(y_true, anomaly_scores, threshold):
    """
    Évalue le modèle avec l'algorithme "Point-Adjust" (Tolérance aux chevauchements).
    """
    y_pred = (anomaly_scores > threshold).astype(int)
    y_pred_adjusted = y_pred.copy()

    in_anomaly_segment = False
    segment_start = 0

    for i in range(len(y_true)):
        if y_true[i] == 1 and not in_anomaly_segment:
            in_anomaly_segment = True
            segment_start = i
        elif y_true[i] == 0 and in_anomaly_segment:
            in_anomaly_segment = False
            # Ajustement si une alerte a été levée PENDANT l'événement
            if sum(y_pred[segment_start:i]) > 0:
                y_pred_adjusted[segment_start:i] = 1

    # Fermeture de sécurité si l'anomalie va jusqu'à la fin du dataset
    if in_anomaly_segment and sum(y_pred[segment_start:len(y_true)]) > 0:
        y_pred_adjusted[segment_start:len(y_true)] = 1

    try:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred_adjusted).ravel()
    except ValueError:
        tn, fp, fn, tp = 0, 0, 0, 0

    precision = precision_score(y_true, y_pred_adjusted, zero_division=0)
    recall = recall_score(y_true, y_pred_adjusted, zero_division=0)
    f1 = f1_score(y_true, y_pred_adjusted, zero_division=0)

    try:
        roc_auc = roc_auc_score(y_true, anomaly_scores)
    except ValueError:
        roc_auc = 0.5

    print("\n--- MATRICE DE CONFUSION (AVEC OVERLAP) ---")
    print(f"Vrais Négatifs (TN): {tn:4d} | Faux Positifs (FP): {fp:4d}")
    print(f"Faux Négatifs (FN): {fn:4d} | Vrais Positifs (TP): {tp:4d}")
    print("-" * 40)
    print(f"Precision: {precision:.4f} | Recall: {recall:.4f}")
    print(f"F1-Score:  {f1:.4f} | ROC-AUC: {roc_auc:.4f}\n")

    return {"f1": f1, "roc_auc": roc_auc, "tp": tp, "fp": fp}