# Vector Quantize PyTorch · MetaX C550

[简体中文](README.zh-CN.md) · [English](README.md) · [评测](EVALUATION.zh-CN.md) · [MXPilot](https://www.gitlink.org.cn/MXPilot/mxpilot)

**分组残差向量量化、分级取码与重建**

本机原版与补丁配对复跑 · 2026-12-22  
在补丁版的 1 组必测进程记录中，CPU 参考和设备输出共比较 1,032,192 个元素，零超差。含重复比较。此处记录的是功能结果，正式 E2/E3 和性能评估仍待完成。

> 仅限所测分组和码本配置。

## 先核对已有结果

电脑上只需 Git 和 Python 3.10+，克隆后无需联网、模型或显卡。


```bash
git clone https://www.gitlink.org.cn/MXPilot/maca-vector-quantize-pytorch-92a38e34.git
cd maca-vector-quantize-pytorch-92a38e34
python3 -IB evaluate.py --verify
```


看到 `VERIFIED` 表示文件摘要、测试清单和历史结果一致。查看[结果摘要](results.json)与[逐项记录](EVALUATION.zh-CN.md)。

## 取得上游代码和补丁

[MIT](LICENSE) · [649c7a79962a217d32d8f9ba85bfa23fbe114036](https://github.com/lucidrains/vector-quantize-pytorch/tree/649c7a79962a217d32d8f9ba85bfa23fbe114036) · [补丁](candidate.diff)


```bash
curl --fail --location --proto "=https" --proto-redir "=https" https://codeload.github.com/lucidrains/vector-quantize-pytorch/tar.gz/649c7a79962a217d32d8f9ba85bfa23fbe114036 -o upstream.tar.gz
python3 -IB evaluate.py --check-patch --archive upstream.tar.gz
python3 -IB evaluate.py --export patched-src --archive upstream.tar.gz
```


导出命令只写入全新的目录。测试器从相同压缩包单独解压和打补丁，不会读取或覆盖你的工作副本。

## 在 C550 上复跑

测试环境为单张 MetaX C550 切片、MACA 3.10.2.6、PyTorch 2.10.0+metax3.10.2.6 和 Python 3.12。 在已安装沐曦版 PyTorch 的 Linux 环境中执行。用普通用户创建独立环境，保留厂商提供的基础包。


```bash
python3.12 -m venv --system-site-packages .venv
. .venv/bin/activate
python3 -m pip install --only-binary=:all: --no-deps --require-hashes -r requirements.txt
python3 -IB evaluate.py --run --archive upstream.tar.gz
```


每组成功会输出 `REPLAY_OK`。依赖文件仅含实测时额外安装的包，基础环境见 [environment.json](environment.json)。

## 补丁涉及的原文件

- [vector_quantize_pytorch/vector_quantize_pytorch.py](https://github.com/lucidrains/vector-quantize-pytorch/blob/649c7a79962a217d32d8f9ba85bfa23fbe114036/vector_quantize_pytorch/vector_quantize_pytorch.py)
- [vector_quantize_pytorch/residual_vq.py](https://github.com/lucidrains/vector-quantize-pytorch/blob/649c7a79962a217d32d8f9ba85bfa23fbe114036/vector_quantize_pytorch/residual_vq.py)
