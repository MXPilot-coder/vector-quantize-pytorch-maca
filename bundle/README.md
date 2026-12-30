# Vector Quantize PyTorch · MetaX C550

[简体中文](README.zh-CN.md) · [English](README.md) · [Evaluation](EVALUATION.md) · [MXPilot](https://www.gitlink.org.cn/MXPilot/mxpilot)

**Grouped residual vector quantization, code lookup and reconstruction**

Local paired replay · 2026-12-22  
The 1 required candidate runs recorded 1,032,192 element comparisons against CPU references with zero tolerance violations.Counts include repeated comparisons. Formal E2/E3 qualification and performance evaluation remain open.

> Restricted to the tested groups and codebooks.

## Verify the saved results first

Install Git and Python 3.10+. After cloning, this step needs no network, model or GPU.


```bash
git clone https://www.gitlink.org.cn/MXPilot/maca-vector-quantize-pytorch-92a38e34.git
cd maca-vector-quantize-pytorch-92a38e34
python3 -IB evaluate.py --verify
```


`VERIFIED` means the manifests and recorded checks agree. Inspect the [results](results.json) and [case table](EVALUATION.md).

## Prepare the patched source

[MIT](LICENSE) · [649c7a79962a217d32d8f9ba85bfa23fbe114036](https://github.com/lucidrains/vector-quantize-pytorch/tree/649c7a79962a217d32d8f9ba85bfa23fbe114036) · [Patch](candidate.diff)


```bash
curl --fail --location --proto "=https" --proto-redir "=https" https://codeload.github.com/lucidrains/vector-quantize-pytorch/tar.gz/649c7a79962a217d32d8f9ba85bfa23fbe114036 -o upstream.tar.gz
python3 -IB evaluate.py --check-patch --archive upstream.tar.gz
python3 -IB evaluate.py --export patched-src --archive upstream.tar.gz
```


Export writes to a new directory. The test runner uses separate temporary trees. It leaves your working checkout untouched.

## Replay on C550

The recorded setup used one MetaX C550 slice, MACA 3.10.2.6, PyTorch 2.10.0+metax3.10.2.6 and Python 3.12. Use a Linux account without root privileges on a MetaX PyTorch installation. Keep vendor packages available in a fresh virtual environment.


```bash
python3.12 -m venv --system-site-packages .venv
. .venv/bin/activate
python3 -m pip install --only-binary=:all: --no-deps --require-hashes -r requirements.txt
python3 -IB evaluate.py --run --archive upstream.tar.gz
```


Each successful case prints `REPLAY_OK`. The requirements list contains only extra wheels. Check [environment.json](environment.json) for the base environment.

## Upstream files changed by this patch

- [vector_quantize_pytorch/vector_quantize_pytorch.py](https://github.com/lucidrains/vector-quantize-pytorch/blob/649c7a79962a217d32d8f9ba85bfa23fbe114036/vector_quantize_pytorch/vector_quantize_pytorch.py)
- [vector_quantize_pytorch/residual_vq.py](https://github.com/lucidrains/vector-quantize-pytorch/blob/649c7a79962a217d32d8f9ba85bfa23fbe114036/vector_quantize_pytorch/residual_vq.py)
