# DuoLayer

让摩尔线程大显存显卡优先跑本地 GGUF 模型，把 NVIDIA 留给桌面和其他应用。单卡预计放不下模型时，DuoLayer 可以尝试让两张卡分层推理。

**[下载 Windows x64 预览版](https://github.com/yuyuezhou0806/duolayer/releases/tag/v0.1.0)** · [llama.cpp 多卡原理](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md) · [真机验证步骤](#真机验证)

DuoLayer 是独立的 llama.cpp 启动助手。它读取 GGUF 元数据，按可用显存选卡，启动本机服务，并通过加载日志和一次真实文本生成验证分配结果。支持中文桌面界面和 Python 命令行。

> **实验状态** · 已在 Windows 11 和 RTX 4060 Ti 上完成 Vulkan 单卡推理。MTT S180（庐山）与 RTX 5060 的组合仅做过模拟测试，尚待真机验证。请先确认两套驱动能共存、同一份 Vulkan 运行库能列出两张卡。显存各自独立，8 GB 加 96 GB 无法直接变成可供任意 CUDA 程序使用的 104 GB 显存。跨卡传输也可能降低生成速度。

## Windows 快速开始

1. 从 [Release](https://github.com/yuyuezhou0806/duolayer/releases/tag/v0.1.0) 下载 **DuoLayer.exe**。预览包未做代码签名，可用 `Get-FileHash .\DuoLayer.exe -Algorithm SHA256` 与发布页校验值核对。无需安装 Python。
2. 点击 **安装 Vulkan 版**。程序优先校验 EXE 同目录中的 [官方 b13810 压缩包](https://github.com/ggml-org/llama.cpp/releases/download/b13810/llama-b13810-bin-win-vulkan-x64.zip)，没有离线包时从 GitHub 下载约 30 MiB。离线安装时请保留文件名 `llama-b13810-bin-win-vulkan-x64.zip`。也可点 **选择程序** 使用自己信任的 `llama-server.exe`。
3. 点 **检测显卡**，选择一个本地文本生成 GGUF 模型。建议先用小模型，例如 [SmolLM2 135M Instruct 的 Q4_K_M 版本](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/main)。模型和显卡驱动需自行准备。多分片文件须放在一起并保留原名。
4. 点 **预估显存** 查看策略，点 **推理自检** 确认实际分配。自检完成后释放模型。首次运行可能需要等待 Vulkan 编译着色器。
5. 点 **启动服务**。验证通过后，点击 **复制访问密钥**，再打开聊天页粘贴密钥。关闭窗口或点击 **停止** 将结束本次服务。

支持 OpenAI 兼容客户端。默认 API 地址为 `http://127.0.0.1:18080/v1`，模型名为 `duolayer`。密钥每次启动都会更换，请勿把密钥或含密钥的终端截图发到公开渠道。

## 怎么选卡

| 模式 | 行为 |
| --- | --- |
| 自动 | 优先使用可容纳模型的摩尔线程卡，其次尝试 NVIDIA 单卡。单卡预计都放不下时才规划分层。 |
| 仅摩尔线程 / 仅 NVIDIA | 只用指定厂商的单卡，适合做基准测试。 |
| 双卡分层 | 要求一张摩尔线程和一张 NVIDIA 都由同一个 llama-server 列为 Vulkan 设备。适合验证两卡能否合作。 |

- 用 `--list-devices` 读取实时可用显存，按设备名识别厂商。只在同一个 Vulkan 后端配对，避免把同一块卡的 CUDA 和 Vulkan 入口算成两块。专用 CUDA 或 MUSA 入口可以用于单卡，仍需运行库支持相同的参数、日志和接口。
- 估算需求包含所有 GGUF 分片大小和 FP16 KV 缓存。对支持的全注意力架构按上下文、层数、KV 头数及维度计算。对未知架构、滑动窗口和部分混合架构暂按 2,048 MiB 估算，长上下文可能远超此值。
- 每张卡默认另外预留 1,536 MiB。双卡用 `--split-mode layer` 和 `--tensor-split` 按可用预算分层，已知层数时考虑整层取整。文件大小、输出层和各层实际占用可能不均，预留值也不限制驱动的实际内存使用。显存不足时可先缩短上下文、换小一点的量化模型，或手动选择双卡分层重试。
- 分配由 [llama.cpp](https://github.com/ggml-org/llama.cpp) 执行。DuoLayer 指定全部可卸载层、关闭自动调整，保留一个推理槽。CPU 仍负责部分工作。此版本面向文本生成，不加载多模态投影器，也不更改游戏或系统显卡设置。

## 真机验证

先检查主板是否有两条可用长槽，核对电气通道数、显卡厚度、机箱散热和供电。确认显卡驱动支持当前系统后，按以下顺序测试，先用一个能在两张显卡上分别放下的小模型。

| 步骤 | 通过条件 |
| --- | --- |
| 检测显卡 | 分别出现 NVIDIA 及摩尔线程型号，且两者拥有不同的 Vulkan 编号。 |
| 仅摩尔线程、仅 NVIDIA | 每张卡各自完成一次自检，再分别发一个有已知答案的问题，检查文本质量。 |
| 双卡分层 | 两张卡分别报告大于零的模型权重缓冲区，并在同一次加载中返回非空文本和正数 token 计数。 |
| 自动模式 | 换成目标模型，核对选卡、实际分配和生成结果。对能单卡运行的模型，也可和双卡比较速度。 |

自检会检查未授权请求被拒绝、模型别名匹配，以及一次短文本生成。仅列出两张卡、初始化了 KV 缓存或分配了计算缓冲区都不足以通过双卡验证。通过自检也不能证明长时间运行稳定、结果完全正确或双卡提速。

## 从源码运行

使用 Python 3.10+，命令行只依赖标准库。图形界面还需 Tk。以下命令在仓库根目录运行，模型路径请按实际修改。

```powershell
python -m duolayer install
python -m duolayer scan
python -m duolayer plan  "D:\Models\model.gguf" --ctx 4096
python -m duolayer check "D:\Models\model.gguf" --mode split --ctx 2048
python -m duolayer serve "D:\Models\model.gguf" --mode auto --reserve 1536 --port 18080
python -m duolayer gui
```

离线安装使用 `python -m duolayer install --archive .\llama-b13810-bin-win-vulkan-x64.zip`。若使用已有运行库，在 `scan`、`plan`、`check`、`serve` 后加 `--server "D:\llama\llama-server.exe"`。可选模式为 `auto`、`mtt`、`nvidia` 和 `split`。

安装器固定使用 [官方 Windows x64 Vulkan b13810](https://github.com/ggml-org/llama.cpp/releases/tag/b13810)，校验原始压缩包 SHA-256 和解压后的文件集合，再安装至 `%LOCALAPPDATA%\DuoLayer\b13810-vulkan-x64`。若同名目录已存在且校验失败，程序会保留它并停止安装。运行库压缩包 SHA-256 为 `7850b6925a12084c97f459ef95c710d979319f3fa1975d5f10f797418b9eb87a`。

## 测试和构建

```powershell
python -m unittest discover -s tests -v
python -m pip install pyinstaller==6.22.3
python -m PyInstaller --onefile --windowed --name DuoLayer --paths . duolayer\__main__.py
```

39 项离线测试覆盖选卡、分片和缓存估算、运行库校验、推理结果与进程清理。真实单卡测试使用 Windows 11、RTX 4060 Ti 8 GB、b13810 和 SmolLM2 135M Instruct Q4_K_M。上下文为 2,048 时，模型缓冲区为 98.87 MiB，KV 缓存为 45 MiB，短文本生成和聊天接口均通过。双卡测试数据来自模拟设备清单和日志。

本项目与摩尔线程、NVIDIA、llama.cpp 均无官方隶属关系。发布包不含驱动、上游运行库或模型。
