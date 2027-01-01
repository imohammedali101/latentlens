"""Category Precision@k. Labels are used only here, never for ranking."""


def precision_at_k(retrieved_labels, query_labels):
    return (retrieved_labels == query_labels.unsqueeze(1)).double().mean(1)


def summarize(precision, query_labels, classes=10):
    per_class = []
    for c in range(classes):
        chosen = precision[query_labels == c]
        per_class.append(chosen.mean().item() if len(chosen) else None)
    return {"overall": precision.mean().item(), "per_class": per_class}
