import torch


@torch.no_grad()
def rmt_embeddings(model, x):
    emb = {}

    y = model.stem(x)
    emb["stem"] = y

    for i, stage in enumerate(model.stages, start=1):
        y = stage(y)
        emb[f"stage{i}"] = y

    skips = [emb["stage3"], emb["stage2"], emb["stage1"], emb["stem"]]
    for block, skip in zip(model.decoder, skips):
        y = block(y, skip)
    emb["decoder"] = y

    radio_map = model.head(y).squeeze(1)
    return radio_map, emb
