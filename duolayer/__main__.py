"""DuoLayer GUI and scriptable command line."""

import argparse
import sys
import threading
from pathlib import Path

from duolayer import __version__
from duolayer.engine import Session, prepare, scan
from duolayer.planner import MODES
from duolayer.runtime import available_server, install_runtime


def ready(session):
    print(f"聊天页  {session.url}/\nAPI  {session.url}/v1   模型  duolayer")
    print("本次访问密钥（请勿分享）", session.key)
    print("按 Ctrl+C 结束服务并释放显存。", flush=True)


def main():
    parser = argparse.ArgumentParser(prog="duolayer", description="摩尔线程 + NVIDIA 本地 GGUF 推理助手")
    parser.add_argument("--version", action="version", version=__version__)
    subs = parser.add_subparsers(dest="cmd")
    subs.add_parser("gui", help="图形界面（默认）")
    setup = subs.add_parser("install", help="安装并校验 Windows x64 Vulkan 运行库")
    setup.add_argument("--archive", type=Path, help="离线安装官方 b13810 运行库压缩包")
    for cmd, help_text in [("scan", "列出可用显卡"), ("plan", "估算分配方案"),
                           ("check", "验证权重加载与文本推理后退出"), ("serve", "验证并启动本地 API")]:
        sub = subs.add_parser(cmd, help=help_text)
        sub.add_argument("--server", type=Path, help="指定可信 llama-server 路径")
        if cmd != "scan":
            sub.add_argument("model", type=Path, help="本地 GGUF 模型路径")
            sub.add_argument("--mode", choices=MODES, default="auto")
            sub.add_argument("--ctx", type=int, default=4096)
            sub.add_argument("--reserve", type=int, default=1536, help="每卡预留 MiB")
            if cmd != "plan":
                sub.add_argument("--port", type=int, default=18080)
    args = parser.parse_args()
    if args.cmd in (None, "gui"):
        from duolayer.gui import launch
        return launch()
    if args.cmd == "install":
        print(install_runtime(archive=args.archive))
        return
    server = args.server or available_server()
    if not server:
        parser.error("请运行 python -m duolayer install，或用 --server 指定运行库。")
    if args.cmd == "scan":
        scan(server)
        return
    plan = prepare(server, args.model, args.ctx, args.mode, args.reserve)
    if args.cmd != "plan":
        Session(server, plan, args.port).run(threading.Event(), args.cmd == "serve", ready)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as exc:
        if sys.stderr is None:
            from tkinter import messagebox
            messagebox.showerror("DuoLayer", str(exc))
        else:
            print(f"DuoLayer · {exc}", file=sys.stderr)
        sys.exit(1)
