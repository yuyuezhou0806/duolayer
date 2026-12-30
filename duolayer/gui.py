"""Windows desktop client. Only the UI thread calls Tk."""

from __future__ import annotations

import os
import queue
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, ttk

from . import __version__
from .engine import Session, prepare, scan
from .planner import MODES
from .runtime import available_server, install_runtime

FONT = "Microsoft YaHei UI"
BG, INK, TEAL, MUTED = "#f5f7f9", "#102639", "#00695f", "#466073"


class App:
    def __init__(self, root):
        self.root = root
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.busy = self.closing = False
        self.session = None
        self.inputs = []
        root.title(f"DuoLayer   ·   本地推理    {__version__}")
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.option_add("*Font", (FONT, 10))
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TCombobox", padding=6, fieldbackground="white", bordercolor="#ccd6df")
        style.map("TCombobox", fieldbackground=[("readonly", "white")])
        header = tk.Frame(root, bg=INK, padx=23, pady=14)
        header.pack(fill="x")
        tk.Label(header, text="DuoLayer", font=("Segoe UI", 18, "bold"),
                 bg=INK, fg="white").pack(side="left")
        tk.Label(header, text="  /   本地大模型", bg=INK, fg="#b9cbd6").pack(side="left")
        self.badge = tk.Label(header, text="就绪", bg=INK, fg="#7ce3cc")
        self.badge.pack(side="right")
        pane = tk.Frame(root, bg=BG, padx=23, pady=16)
        pane.pack(fill="both", expand=True)
        pane.columnconfigure(1, weight=1)
        self.server = tk.StringVar(value=str(available_server() or ""))
        self.model = tk.StringVar()
        self.label(pane, "运行库", 0)
        self.entry(pane, self.server).grid(row=0, column=1, sticky="ew", ipady=6)
        self.button(pane, "选择程序", lambda: self.browse(False)).grid(row=0, column=2, padx=(8, 0))
        self.button(pane, "安装 Vulkan 版", lambda: self.start("install")).grid(row=0, column=3, padx=(8, 0))
        self.label(pane, "GGUF 模型", 1)
        self.entry(pane, self.model).grid(row=1, column=1, columnspan=2, sticky="ew", ipady=6, pady=11)
        self.button(pane, "选择模型…", lambda: self.browse(True)).grid(row=1, column=3, padx=(8, 0), sticky="ew")
        settings = tk.Frame(pane, bg=BG)
        settings.grid(row=2, column=0, columnspan=4, sticky="ew")
        cols = ["选卡策略", "上下文长度", "每卡预留 (MiB)", "本机端口"]
        self.mode = ttk.Combobox(settings, state="readonly", values=list(MODES.values()),
                                 font=(FONT, 10), width=20)
        self.mode.current(0)
        self.inputs.append(self.mode)
        self.fields = [tk.StringVar(value=value) for value in ("4096", "1536", "18080")]
        editors = [self.mode] + [self.entry(settings, var, 10) for var in self.fields]
        for col, editor in enumerate(editors):
            settings.columnconfigure(col, weight=2 if col == 0 else 1)
            self.label(settings, cols[col], 0, col)
            editor.grid(row=1, column=col, sticky="ew", padx=(0, 10 if col < 3 else 0),
                        pady=(5, 0), ipady=0 if col == 0 else 6)
        actions = tk.Frame(pane, bg=BG)
        actions.grid(row=3, column=0, columnspan=4, sticky="ew", pady=(17, 12))
        for action, name in [("scan", "检测显卡"), ("plan", "预估显存"), ("check", "推理自检"), ("serve", "启动服务")]:
            self.button(actions, name, lambda a=action: self.start(a), action == "serve").pack(side="left", padx=(0, 8))
        self.stop_btn = self.button(actions, "停止", self.stop, managed=False)
        self.stop_btn.pack(side="right")
        self.stop_btn.config(state="disabled")
        pane.rowconfigure(4, weight=1)
        self.report = tk.Text(pane, width=82, height=10, wrap="word", bg="#e6eef3", fg=INK,
                              font=(FONT, 10), relief="flat", padx=14, pady=10, spacing3=3,
                              state="disabled", cursor="arrow")
        self.report.grid(row=4, column=0, columnspan=4, sticky="nsew")
        footer = tk.Frame(pane, bg=BG)
        footer.grid(row=5, column=0, columnspan=4, sticky="ew", pady=(12, 0))
        self.hint = tk.Label(footer, text="仅在本机运行  ·  双卡分层为实验功能", bg=BG, fg=MUTED)
        self.hint.pack(side="left")
        self.chat = self.button(footer, "打开聊天页", self.open_chat, managed=False)
        self.copy = self.button(footer, "复制访问密钥", self.copy_key, managed=False)
        for btn in (self.chat, self.copy):
            btn.pack(side="right", padx=(8, 0))
            btn.config(state="disabled")
        self.write("选择 llama-server.exe 或安装官方 Vulkan 版，再选择本地 GGUF 模型。\n"
                   "自动模式优先使用摩尔线程单卡。单卡预计放不下时，尝试两张 Vulkan 显卡分层。\n"
                   "首次使用建议先做推理自检。安装时优先校验 EXE 旁的官方离线包，否则从 GitHub 下载。")
        root.update_idletasks()
        root.minsize(root.winfo_reqwidth(), root.winfo_reqheight() - 90)
        root.after(80, self.pump)

    def label(self, parent, text, row, col=0):
        tk.Label(parent, text=text, bg=BG, fg=MUTED, anchor="w").grid(
            row=row, column=col, sticky="w", padx=(0, 14))

    def entry(self, parent, var, width=32):
        widget = tk.Entry(parent, textvariable=var, width=width, relief="flat", fg=INK,
                          highlightthickness=1, highlightbackground="#ccd6df", highlightcolor=TEAL)
        self.inputs.append(widget)
        return widget

    def button(self, parent, name, fn, primary=False, managed=True):
        btn = tk.Button(parent, text=name, command=fn, relief="flat", padx=12, pady=5,
                        bg=TEAL if primary else "#dce6ec", fg="white" if primary else INK,
                        activebackground="#bdddd9", activeforeground=INK, borderwidth=0, cursor="hand2")
        if managed:
            self.inputs.append(btn)
        return btn

    def browse(self, model):
        pattern = ("GGUF", "*.gguf") if model else ("llama-server", "*.exe" if os.name == "nt" else "*")
        path = filedialog.askopenfilename(parent=self.root, filetypes=[pattern])
        if path:
            (self.model if model else self.server).set(path)

    def write(self, text, clear=False):
        self.report.config(state="normal")
        if clear:
            self.report.delete("1.0", "end")
        self.report.insert("end", text + "\n")
        self.report.see("end")
        self.report.config(state="disabled")

    def start(self, action):
        if self.busy:
            return
        server, model = self.server.get().strip(), self.model.get().strip()
        mode = list(MODES)[self.mode.current()]
        values = [var.get() for var in self.fields]
        self.busy = True
        self.cancel.clear()
        for item in self.inputs:
            item.config(state="disabled")
        if action in ("serve", "check"):
            self.stop_btn.config(state="normal")
        self.badge.config(text="处理中", fg="#7ce3cc")
        self.write("请稍候…", True)

        def log(text):
            self.events.put(("log", text))

        def worker():
            status = "已完成"
            try:
                if action == "install":
                    self.events.put(("server", str(install_runtime(log))))
                elif not server:
                    raise ValueError("请先安装 Vulkan 版，或选择可信的 llama-server.exe。")
                elif action == "scan":
                    scan(Path(server), log)
                elif not model:
                    raise ValueError("请先选择 GGUF 模型。")
                else:
                    try:
                        ctx, reserve, port = map(int, values)
                    except ValueError:
                        raise ValueError("上下文、预留显存和端口请填写整数。") from None
                    plan = prepare(Path(server), model, ctx, mode, reserve, log)
                    if action != "plan":
                        session = Session(Path(server), plan, port, log)
                        session.run(self.cancel, action == "serve",
                                    lambda session: self.events.put(("ready", session)))
            except Exception as exc:
                status = "未通过"
                log(str(exc))
            finally:
                self.events.put(("done", "已停止" if self.cancel.is_set() else status))

        threading.Thread(target=worker, daemon=True).start()

    def pump(self):
        while not self.events.empty():
            kind, data = self.events.get_nowait()
            if kind == "log":
                self.write(data)
            elif kind == "server":
                self.server.set(data)
            elif kind == "ready":
                self.session = data
                self.badge.config(text="服务运行中")
                self.hint.config(text=f"{data.url}/v1   ·   duolayer")
                self.chat.config(state="normal")
                self.copy.config(state="normal")
                self.write("访问聊天页时请粘贴本次密钥。关闭窗口将释放模型。")
            elif kind == "done":
                self.busy = False
                self.session = None
                self.badge.config(text=data, fg="#ffb3a0" if data == "未通过" else "#7ce3cc")
                for item in self.inputs:
                    item.config(state="readonly" if item is self.mode else "normal")
                for item in (self.stop_btn, self.chat, self.copy):
                    item.config(state="disabled")
                self.hint.config(text="仅在本机运行  ·  双卡分层为实验功能")
                if data == "已停止":
                    self.write("服务已停止。")
        if self.closing and not self.busy:
            self.root.destroy()
        else:
            self.root.after(80, self.pump)

    def copy_key(self):
        if self.session:
            self.root.clipboard_clear()
            self.root.clipboard_append(self.session.key)
            self.badge.config(text="密钥已复制")

    def open_chat(self):
        if self.session:
            webbrowser.open(self.session.url + "/")

    def stop(self):
        self.cancel.set()
        self.badge.config(text="正在停止…")
        self.stop_btn.config(state="disabled")

    def close(self):
        self.closing = True
        if self.busy:
            self.stop()


def launch():
    if os.name == "nt":
        import ctypes
        ctypes.windll.user32.SetProcessDPIAware()
    root = tk.Tk()
    App(root)
    root.mainloop()
