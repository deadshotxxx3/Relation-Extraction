from pathlib import Path

MODEL = "bert-base-uncased"
MAX_LEN = 128
MARKERS = ("[E1]", "[/E1]", "[E2]", "[/E2]")
DATA = Path("data/processed")

def build_marked_text(record):
    words = list(record["tokens"])
    for key, opening, closing in (
        ("e1", MARKERS[0], MARKERS[1]),
        ("e2", MARKERS[2], MARKERS[3])
    ):
        positions = record[key]
        if not positions:
            raise ValueError(f"Missing {key} in record {record['id']}")
        start, end = min(positions), max(positions)
        words[start] = opening + " " + words[start]
        words[end] += " " + closing
    return " ".join(words)

def encode(record, tokenizer):
    ids = tokenizer.encode(build_marked_text(record), add_special_tokens=False)
    window_size = MAX_LEN - 2

    if len(ids) > window_size:
        positions = [ids.index(tokenizer.convert_tokens_to_ids(m)) for m in MARKERS]
        first, last = min(positions), max(positions)

        if last - first + 1 > window_size:
            raise ValueError(f"Entity pair exceeds BERT window in {record['id']}")

        centered_start = (first + last - (window_size - 1)) // 2
        start = max(0, min(centered_start, len(ids) - window_size))
        ids = ids[start:start + window_size]

    return {"input_ids": tokenizer.build_inputs_with_special_tokens(ids)}

def main():
    import torch
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        set_seed,
    )

    from src.relation_extraction.config import LABELS, LABEL_TO_ID, SEED
    from src.relation_extraction.evaluate import evaluate, official_f1
    from src.relation_extraction.nn.data_utils import load_jsonl

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    tokenizer.add_special_tokens({"additional_special_tokens": list(MARKERS)})
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=len(LABELS), label2id=LABEL_TO_ID,
        id2label=dict(enumerate(LABELS)),
    )
    model.resize_token_embeddings(len(tokenizer))
    model.to(device)
    collate = DataCollatorWithPadding(tokenizer)

    def load_split(split):
        rows = load_jsonl(DATA / f"{split}.jsonl")
        features = []
        for row in rows:
            feature = encode(row, tokenizer)
            feature["labels"] = LABEL_TO_ID[row["label"]]
            features.append(feature)
        loader = DataLoader(features, batch_size=32,
                            shuffle=(split == "train"),
                            collate_fn=collate)
        return rows, loader

    @torch.inference_mode()
    def predict(loader):
        model.eval()
        predictions = []
        for batch in loader:
            batch.pop("labels")
            logits = model(**batch.to(device)).logits
            predictions.extend(
                LABELS[i] for i in logits.argmax(dim=1).tolist())
        return predictions

    _, train_loader = load_split("train")
    dev, dev_loader = load_split("dev")
    dev_labels = [row["label"] for row in dev]
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    best_score = float("-inf")
    for epoch in range(1, 5):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch.to(device)).loss
            loss.backward()
            optimizer.step()
        score, _ = official_f1(dev_labels, predict(dev_loader))
        print(f"Epoch {epoch}: dev official_f1={score:.4f}", flush=True)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().to("cpu", copy=True)
                          for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    print(f"Selected epoch {best_epoch}, dev official_f1={best_score:.4f}")
    for split in ("test", "test_noisy"):
        rows, loader = load_split(split)
        evaluate([r["id"] for r in rows], [r["label"] for r in rows],
                 predict(loader), name="bert", split=split)


if __name__ == "__main__":
    main()