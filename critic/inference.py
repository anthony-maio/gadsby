"""Uncalibrated critic predictions with explicit character coverage."""

import torch

from critic.windows import collate_windows, make_windows, stitch_probabilities


def predict_text(model, tokenizer, text: str, *, window_size: int = 128,
                 stride: int = 64, repeat2: bool = False, device: str = "cpu") -> dict:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Prediction requires nonempty text")
    windows = make_windows({"id": "inference", "text": text, "spans": []}, tokenizer,
                           window_size=window_size, stride=stride, repeat2=repeat2)
    model = model.to(device)
    was_training = model.training
    model.eval()
    probabilities, fractions, humanizer_scores = [], [], []
    segment_probabilities, mixed_probabilities, humanizer_probabilities = [], [], []
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    try:
        with torch.inference_mode():
            for window in windows:
                batch = collate_windows([window], pad_id,
                                        padding_side=getattr(tokenizer, "padding_side", "right"))
                outputs = model(**{name: batch[name].to(device) for name in (
                    "input_ids", "attention_mask", "special_tokens_mask", "supervision_mask")})
                token = outputs["token_logits"].float().softmax(-1)[0].cpu()
                segment = outputs["segment_logits"].float().softmax(-1)[0].cpu()
                mixed = outputs["mixed_logits"].float().softmax(-1)[0].cpu()
                humanizer = outputs["humanizer_logits"].float().softmax(-1)[0].cpu()
                if not all(torch.isfinite(p).all() for p in (token, segment, mixed, humanizer)):
                    raise ValueError("Critic produced nonfinite probabilities")
                probabilities.append(token)
                fractions.append(float(segment @ torch.linspace(0, 1, 15)))
                humanizer_scores.append(float(humanizer[2]))
                segment_probabilities.append(segment.tolist())
                mixed_probabilities.append(mixed.tolist())
                humanizer_probabilities.append(humanizer.tolist())
    finally:
        model.train(was_training)
    character_probabilities, counts = stitch_probabilities(windows, probabilities, len(text))
    labels = ("human", "assisted", "generated")
    spans = []
    # Merge contiguous covered characters with the same argmax. Probabilities in
    # the span are their mean; the full per-character values remain available.
    position = 0
    while position < len(text):
        if counts[position] == 0:
            position += 1
            continue
        label = int(character_probabilities[position].argmax())
        end = position + 1
        while (end < len(text) and counts[end] > 0
               and int(character_probabilities[end].argmax()) == label):
            end += 1
        spans.append({"start": position, "end": end, "label": labels[label],
                      "probabilities": character_probabilities[position:end].mean(0).tolist()})
        position = end
    content = torch.tensor([not char.isspace() for char in text], dtype=torch.bool)
    covered_content = (counts > 0) & content
    coverage_fraction = float(covered_content.sum() / content.sum())
    return {
        "text": text, "spans": spans,
        "window_ai_fractions": fractions,
        "max_window_ai_fraction": max(fractions),
        "coverage_fraction": coverage_fraction,
        "humanizer_probability": max(humanizer_scores),
        "score_definition": "expected_ai_fraction_v1",
        "probabilities_calibrated": False,
        "label_order": list(labels),
        "character_probabilities": character_probabilities.tolist(),
        "character_observation_counts": counts.tolist(),
        "window_segment_probabilities": segment_probabilities,
        "window_mixed_probabilities": mixed_probabilities,
        "window_humanizer_probabilities": humanizer_probabilities,
    }
