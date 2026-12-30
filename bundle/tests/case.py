import sys
import importlib.util
from pathlib import Path
import torch

B, N, G, Q, D, K = 4, 96, 3, 4, 12, 128


def _load(name):
    fullname = 'vector_quantize_pytorch.' + name
    path = Path('src/vector_quantize_pytorch') / (name + '.py')
    existing = sys.modules.get(fullname)
    if existing is not None and Path(existing.__file__).resolve() == path.resolve():
        return existing
    spec = importlib.util.spec_from_file_location(fullname, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[fullname] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if existing is None:
            sys.modules.pop(fullname, None)
        else:
            sys.modules[fullname] = existing
        raise
    return module


def _inputs(seed):
    rng = torch.Generator(device='cpu').manual_seed(int(seed))
    for dtype in (torch.float64, torch.float16):
        x = torch.randint(-32, 33, (B, N, G * D), generator=rng, device='cpu').double() / 32
        books = torch.randint(-32, 33, (G, Q, K, D), generator=rng, device='cpu').double()
        for q in range(Q):
            books[:, q].div_(32 * (2 ** q))
        mask = None
        if dtype == torch.float16:
            lengths = torch.tensor([96, 83, 61, 39], device='cpu')
            mask = torch.arange(N, device='cpu')[None, :] < lengths[:, None]
        yield x.to(dtype), books, mask


def _pack(indices, codes, encoded, reconstructions):
    assert indices.shape == (G, B, N, Q)
    assert codes.shape == (G, Q, B, N, D)
    assert encoded.shape == (B, N, G * D)
    assert len(reconstructions) == Q
    assert all(t.shape == encoded.shape for t in reconstructions)
    parts = [indices, codes, encoded, *reconstructions]
    assert all(t.device == encoded.device for t in parts)
    return torch.cat([t.reshape(-1).double() for t in parts])


@torch.no_grad()
def reference(seed):
    results = []
    for x, books, mask in _inputs(seed):
        x = x.double()
        group_indices = []
        group_codes = []
        group_outputs = []
        for g in range(G):
            residual = x[..., g * D:(g + 1) * D].clone()
            output = torch.zeros_like(residual)
            ids = []
            selected = []
            for q in range(Q):
                book = books[g, q]
                delta = residual.unsqueeze(-2) - book
                distances = delta.square().sum(dim=-1)
                idx = distances.argmin(dim=-1)
                code = book.index_select(0, idx.reshape(-1)).reshape(B, N, D)
                if mask is not None:
                    idx = idx.masked_fill(~mask, -1)
                    code = code.masked_fill(~mask.unsqueeze(-1), 0.0)
                ids.append(idx)
                selected.append(code)
                residual = residual - code
                output = output + code
            group_indices.append(torch.stack(ids, dim=-1))
            group_codes.append(torch.stack(selected, dim=0))
            group_outputs.append(output)
        indices = torch.stack(group_indices, dim=0)
        codes = torch.stack(group_codes, dim=0)
        encoded = torch.cat(group_outputs, dim=-1)
        reconstructions = []
        for depth in range(1, Q + 1):
            groups = []
            for g in range(G):
                restored = torch.zeros((B, N, D), dtype=torch.float64, device='cpu')
                for q in range(depth):
                    idx = indices[g, ..., q]
                    valid = idx >= 0
                    restored[valid] += books[g, q][idx[valid]]
                groups.append(restored)
            reconstructions.append(torch.cat(groups, dim=-1))
        results.append(_pack(indices, codes, encoded, reconstructions))
    return torch.cat(results)


@torch.no_grad()
def candidate(seed):
    _load('vector_quantize_pytorch')
    GroupedResidualVQ = _load('residual_vq').GroupedResidualVQ
    device = torch.device('cuda', torch.cuda.current_device())
    results = []
    for x, books, mask in _inputs(seed):
        model = GroupedResidualVQ(
            dim=G * D,
            groups=G,
            num_quantizers=Q,
            codebook_size=K,
            codebook_dim=D,
            shared_codebook=False,
            quantize_dropout=True,
            kmeans_init=False,
            use_cosine_sim=False,
            stochastic_sample_codes=False,
            sync_codebook=False,
            return_zeros_for_masked_padding=True
        ).to(device=device, dtype=x.dtype).eval()
        for g, rvq in enumerate(model.rvqs):
            for q, layer in enumerate(rvq.layers):
                layer.codebook = books[g, q].to(device=device, dtype=x.dtype)
        inputs = x.to(device)
        gpu_mask = None if mask is None else mask.to(device)
        encoded, indices, _ = model(inputs, mask=gpu_mask, freeze_codebook=True)
        assert encoded.is_cuda and indices.is_cuda
        assert indices.dtype == torch.long
        saved_indices = indices.detach().to(device='cpu', copy=True).contiguous()
        restored_indices = saved_indices.to(device)
        codes = model.get_codes_from_indices(restored_indices)
        reconstructions = []
        for depth in range(1, Q + 1):
            prefix = restored_indices[..., :depth].contiguous()
            reconstructions.append(model.get_output_from_indices(prefix))
        results.append(_pack(indices, codes, encoded, reconstructions))
    result = torch.cat(results)
    assert result.is_cuda and result.dtype == torch.float64
    return result
