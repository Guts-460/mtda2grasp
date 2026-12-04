import torch


def residue_attention(model, batch):
    """Return per-example latent-query to residue-key attention."""
    seq_len = model.config_cmap.seq_token_len
    latent_len = model.config_cmap.output_token_len
    x = model.joint_proj(torch.cat((
        model.seq_proj(batch[:, :seq_len, None]),
        model.condition_proj(batch[:, seq_len:seq_len + 2, None]),
        model.h_proj(batch[:, seq_len + 2:, None]),
    ), dim=1))
    result = torch.zeros(len(batch), seq_len, device=batch.device)
    for layer in model.transformer.layers:
        norm = layer.norm1(x)
        output, weights = layer.self_attn(norm, norm, norm, need_weights=True, average_attn_weights=False)
        result += weights[:, :, -latent_len:, :seq_len].mean(dim=(1, 2))
        x = x + layer.dropout1(output)
        norm = layer.norm2(x)
        x = x + layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(norm)))))
    return result / len(model.transformer.layers)
