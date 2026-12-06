"""Evaluate each training row and its attention keys once per layer for a set of queries."""

from probe import torch
from torch.nn import functional as F


def blocks(length, size):
    return (slice(i, min(i + size, length)) for i in range(0, length, size))


def apply_layer(layer, hidden, context_size, block, num_features=None, encoder=None):
    # Horizontal attention uses only a single row, so its result can replace that row in place.
    for row in blocks(hidden.shape[1], block):
        kv = None if encoder is None else encoder[:, row]
        hidden[:, row] = layer.forward_horizontal(hidden[:, row], num_features, kv=kv)
    vertical = layer.cross_row_layer
    projection = vertical.attention.self_attention
    batch, rows, columns, width = hidden.shape
    assert batch == 1 and not projection.training
    for col in blocks(columns, 2):
        features = hidden[0, :, col].transpose(0, 1).contiguous()
        # Native vertical attention takes keys and values only from the first context_size rows.
        key, value = projection.kv_proj(features[:, :context_size]).chunk(2, dim=-1)
        key, value = projection.transpose_for_scores(key), projection.transpose_for_scores(value)
        for row in blocks(rows, block):
            x = features[:, row]
            query = projection.transpose_for_scores(projection.q_proj(x))
            attended = F.scaled_dot_product_attention(query, key, value)
            attended = attended.transpose(1, 2).contiguous().view(x.shape[0], x.shape[1], width)
            response = vertical.attention.output(attended, x)
            output = vertical.output(vertical.intermediate(response), response)
            hidden[0, row, col] = output.transpose(0, 1)


@torch.inference_mode()
def predict(model, X, block=64):
    assert model.bagging_config == 1 and model.device.type == "cpu"
    table = model.get_one_tokenized_data(X, 0)
    n = table["num_context_rows"]
    total = n + table["num_query_rows"]
    net = model.model
    width = net.config.hidden_size
    hidden = torch.empty(1, total, table["data"]["text_embeddings"].shape[2] - 1 + net.num_row_tokens, width)
    target = torch.empty(1, total, 1, width)
    for row in blocks(total, block):
        data = {k: v if k == "column_embeddings" else v[:, row] for k, v in table["data"].items()}
        features, labels = net.apply_embeddings(data, table["task_type"])
        hidden[:, row, :-net.num_row_tokens] = features
        hidden[:, row, -net.num_row_tokens:] = net.row_token
        target[:, row] = labels
    layers = []
    for layer, compress in zip(net.in_context_encoder, net.compression_layers, strict=True):
        apply_layer(layer, hidden, n, block, hidden.shape[2] - net.num_row_tokens)
        tokens = hidden[:, :, -net.num_row_tokens:]
        layers.append(torch.stack([op(tokens[:, :, i]) for i, op in enumerate(compress)], dim=2))
    del hidden
    encoded = net.up_proj(torch.stack(layers).sum(0))
    del layers
    for layer in net.in_context_decoder:
        apply_layer(layer, target, n, block, encoder=encoded)
    logits = net.heads(target[:, n:, -1], False).squeeze(0)
    classes = table["label_classes"][model.target_name]
    _, unordered = net.extract_prediction_classification(logits, classes)
    ordered = model.reorder_logits(unordered, classes, model.classes_)
    return model._aggregate_from_bags([ordered]), encoded[0, :, 0].to(torch.float16).numpy()
