import ctypes
from ctypes import wintypes
import json
import math
import os
import threading
import time
from datetime import datetime
import tkinter as tk

import mss
from PIL import Image
from pynput import keyboard, mouse
import win32con
import win32gui
import win32process

# ================= 配置区 =================
TARGET_EXE = "war3.exe"
TARGET_CLASS = "Warcraft III"
WINDOW_CLIENT_SIZE = (2240, 1680) # 固定 4:3 客户区尺寸（560x420 的精确 4 倍）；设为 None 则自动适配屏幕最大 4:3
TARGET_SIZE = (560, 420)          # 录屏保存尺寸 (4:3，28 的整数倍，300 视觉 Token)
FPS = 5                         # 5 Hz -> 每 200 ms 一帧
SAVE_ROOT = os.path.join("data", "raw")

KEY_WHITELIST = set("qwertyuiopasdfghjklzxcvbnm123456") | {
    "f1", "f2", "f3", "space", "tab", "esc"
}
DRAG_THRESH = 25                # 左键拖动超过 25/1000 判为框选 D(...)，否则为单击 L(...)
# ==========================================

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass

# --- Win32 进程名反查（64 位安全） ---
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.QueryFullProcessImageNameW.argtypes = [
    wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)
]
kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.CloseHandle.restype = wintypes.BOOL

user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
user32.SetWindowRgn.argtypes = [wintypes.HWND, wintypes.HRGN, wintypes.BOOL]
user32.SetWindowRgn.restype = ctypes.c_int
user32.ClipCursor.argtypes = [ctypes.POINTER(wintypes.RECT)]
user32.ClipCursor.restype = wintypes.BOOL
user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
user32.SetCursorPos.restype = wintypes.BOOL
WDA_EXCLUDEFROMCAPTURE = 0x00000011

gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
gdi32.CreateEllipticRgn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
gdi32.CreateEllipticRgn.restype = wintypes.HRGN


def get_exe_name(pid: int) -> str:
    hproc = kernel32.OpenProcess(0x1000, False, pid)
    if not hproc:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(260)
        size = wintypes.DWORD(260)
        if kernel32.QueryFullProcessImageNameW(hproc, 0, buf, ctypes.byref(size)):
            return os.path.basename(buf.value).lower()
        return ""
    finally:
        kernel32.CloseHandle(hproc)


def find_war3_hwnd() -> int:
    found = []

    def cb(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return
        if win32gui.GetClassName(hwnd) != TARGET_CLASS:
            return
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        if get_exe_name(pid) == TARGET_EXE:
            found.append(hwnd)

    win32gui.EnumWindows(cb, None)
    return found[0] if found else 0


def get_client_region(hwnd: int):
    l, t, r, b = win32gui.GetClientRect(hwnd)
    x0, y0 = win32gui.ClientToScreen(hwnd, (l, t))
    return x0, y0, r - l, b - t


def get_work_area():
    rect = wintypes.RECT()
    ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0)  # SPI_GETWORKAREA
    return rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top


def lock_war3_window(hwnd: int, client_size=None):
    win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)

    # 保留/恢复标准窗口标题栏和边框（避免 War3 无边框下鼠标坐标或拖拽异常）
    style = win32gui.GetWindowLong(hwnd, win32con.GWL_STYLE)
    style |= (
        win32con.WS_CAPTION
        | win32con.WS_THICKFRAME
        | win32con.WS_MINIMIZEBOX
        | win32con.WS_MAXIMIZEBOX
        | win32con.WS_SYSMENU
    )
    win32gui.SetWindowLong(hwnd, win32con.GWL_STYLE, style)
    ex_style = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)

    # 计算标题栏和边框占用的额外像素
    border_rect = wintypes.RECT(0, 0, 0, 0)
    ctypes.windll.user32.AdjustWindowRectEx(ctypes.byref(border_rect), style, False, ex_style)
    extra_w = border_rect.right - border_rect.left
    extra_h = border_rect.bottom - border_rect.top

    work_x, work_y, work_w, work_h = get_work_area()
    if client_size is None:
        # 自动取屏幕可用区（扣除任务栏和边框）内最大的精确 4:3 尺寸
        margin = 16
        max_cw = work_w - extra_w - margin * 2
        max_ch = work_h - extra_h - margin * 2
        unit = min(max_cw // 4, max_ch // 3)
        unit = max(200, (unit // 4) * 4)  # 保证宽高都是 16/12 的倍数，严格 4:3
        target_w, target_h = unit * 4, unit * 3
    else:
        target_w, target_h = client_size

    win_w = target_w + extra_w
    win_h = target_h + extra_h
    pos_x = work_x + max(0, (work_w - win_w) // 2)
    pos_y = work_y + max(0, (work_h - win_h) // 2)

    win32gui.SetWindowPos(
        hwnd, 0, pos_x, pos_y, win_w, win_h,
        win32con.SWP_NOZORDER | win32con.SWP_FRAMECHANGED
    )
    l, t, r, b = win32gui.GetClientRect(hwnd)
    actual_w, actual_h = r - l, b - t
    # 高 DPI 下 AdjustWindowRectEx 算出的边框可能有几像素偏差，按实测差值二次补偿
    if actual_w > 0 and actual_h > 0 and (actual_w != target_w or actual_h != target_h):
        win_w += target_w - actual_w
        win_h += target_h - actual_h
        pos_x = work_x + max(0, (work_w - win_w) // 2)
        pos_y = work_y + max(0, (work_h - win_h) // 2)
        win32gui.SetWindowPos(
            hwnd, 0, pos_x, pos_y, win_w, win_h,
            win32con.SWP_NOZORDER | win32con.SWP_FRAMECHANGED
        )
        l, t, r, b = win32gui.GetClientRect(hwnd)
        actual_w, actual_h = r - l, b - t
    print(f"已锁定 War3 窗口，当前客户区尺寸: {actual_w}x{actual_h} (目标 {target_w}x{target_h}，严格 4:3)")
    if actual_w != target_w or actual_h != target_h:
        print("[提示] 若尺寸未生效，可能是 War3 以管理员权限运行，请用管理员终端运行本脚本。")


class War3Recorder:
    def __init__(self, hwnd: int):
        self.hwnd = hwnd
        self.recording = False
        self.should_exit = False

        self.lock = threading.Lock()
        self.events = []
        self.pressed_keys = set()
        self.left_down_pos = None

        # 供悬浮窗读取的实时状态
        self.frame_count = 0
        self.ep_count = 0
        self.last_action = "待机"
        self.overlay_rect = (0, 0, 0, 0)  # (x1, y1, x2, y2) 防误录点击
        self.mouse_locked = True          # 默认开启：War3 在前台时自动限制鼠标在窗口内（F8 切换）
        self._cursor_clipped = False
        self._clip_warned = False
        self.client_rect = get_client_region(hwnd)

    def toggle_mouse_lock(self):
        self.mouse_locked = not self.mouse_locked
        if not self.mouse_locked:
            self.release_cursor_clip()
        print(f"\n[鼠标锁定] {'已开启 (限制在War3内)' if self.mouse_locked else '已关闭 (自由移动)'}")

    def sync_cursor_clip(self):
        if win32gui.IsWindow(self.hwnd):
            self.client_rect = get_client_region(self.hwnd)
        if self.mouse_locked and win32gui.IsWindow(self.hwnd) and self._is_war3_active():
            x0, y0, w, h = self.client_rect
            if w > 0 and h > 0:
                rect = wintypes.RECT(x0, y0, x0 + w, y0 + h)
                ok = user32.ClipCursor(ctypes.byref(rect))
                if not ok and not self._clip_warned:
                    err = ctypes.get_last_error()
                    print(f"[警告] ClipCursor 调用失败 (err={err})，请尝试用管理员权限运行终端。")
                    self._clip_warned = True
                self._cursor_clipped = True
                return
        self.release_cursor_clip()

    def release_cursor_clip(self):
        if self._cursor_clipped:
            user32.ClipCursor(None)
            self._cursor_clipped = False

    def on_move(self, x, y):
        if not self.mouse_locked or not self._is_war3_active():
            return
        x0, y0, w, h = self.client_rect
        if w <= 0 or h <= 0:
            return
        x_max = x0 + w - 1
        y_max = y0 + h - 1
        if x < x0 or x > x_max or y < y0 or y > y_max:
            cx = max(x0, min(x_max, int(x)))
            cy = max(y0, min(y_max, int(y)))
            user32.SetCursorPos(cx, cy)
            rect = wintypes.RECT(x0, y0, x0 + w, y0 + h)
            user32.ClipCursor(ctypes.byref(rect))
            self._cursor_clipped = True

    def toggle_recording(self, refocus_war3: bool = False):
        self.recording = not self.recording
        with self.lock:
            self.events.clear()
            self.left_down_pos = None

        if self.recording:
            self.frame_count = 0
            self.last_action = "录制中..."
            self.mouse_locked = True
            print("\n>>> 开始录制新片段 (Recording，已自动锁定鼠标到War3窗口内，按F8可解锁) <<<")
            if refocus_war3:
                try:
                    win32gui.SetForegroundWindow(self.hwnd)
                except Exception:
                    pass
        else:
            self.mouse_locked = False
            self.release_cursor_clip()
            self.last_action = "已暂停"
            print("\n=== 暂停录制 (Paused，已解锁鼠标) ===")

    def stop_all(self):
        self.recording = False
        self.mouse_locked = False
        self.release_cursor_clip()
        self.should_exit = True

    def _is_on_overlay(self, x: int, y: int) -> bool:
        x1, y1, x2, y2 = self.overlay_rect
        return x1 <= x <= x2 and y1 <= y <= y2

    def _screen_to_norm(self, x: int, y: int):
        x0, y0, w, h = get_client_region(self.hwnd)
        if w <= 0 or h <= 0:
            return None
        if not (x0 <= x < x0 + w and y0 <= y < y0 + h):
            return None
        nx = max(0, min(1000, int(round((x - x0) / w * 1000))))
        ny = max(0, min(1000, int(round((y - y0) / h * 1000))))
        return nx, ny

    def _is_war3_active(self) -> bool:
        return win32gui.GetForegroundWindow() == self.hwnd

    def _normalize_key(self, key):
        if isinstance(key, keyboard.KeyCode):
            if key.char and key.char.isprintable():
                c = key.char.lower()
                if c in KEY_WHITELIST:
                    return c
            # Windows 下按住 Ctrl 时 key.char 是控制字符，用虚拟键码 vk 兜底
            if key.vk is not None:
                if 65 <= key.vk <= 90:      # A-Z
                    c = chr(key.vk).lower()
                    return c if c in KEY_WHITELIST else None
                if 48 <= key.vk <= 57:      # 0-9
                    c = chr(key.vk)
                    return c if c in KEY_WHITELIST else None
            return None
        if isinstance(key, keyboard.Key):
            name = key.name.lower()
            return name if name in KEY_WHITELIST else None
        return None

    # --- pynput 键鼠监听回调 ---
    def on_click(self, x, y, button, pressed):
        if not self.recording:
            return
        if self._is_on_overlay(x, y) or not self._is_war3_active():
            if button == mouse.Button.left and not pressed:
                self.left_down_pos = None
            return
        pos = self._screen_to_norm(x, y)
        if pos is None:
            if button == mouse.Button.left and not pressed:
                self.left_down_pos = None
            return

        if button == mouse.Button.right and pressed:
            with self.lock:
                self.events.append(f"R({pos[0]},{pos[1]})")
        elif button == mouse.Button.left:
            if pressed:
                self.left_down_pos = pos
            elif self.left_down_pos is not None:
                x1, y1 = self.left_down_pos
                x2, y2 = pos
                self.left_down_pos = None
                dist = math.hypot(x2 - x1, y2 - y1)
                ev = f"D({x1},{y1},{x2},{y2})" if dist >= DRAG_THRESH else f"L({x1},{y1})"
                with self.lock:
                    self.events.append(ev)

    def on_press(self, key):
        if key == keyboard.Key.f7:
            self.toggle_recording(refocus_war3=False)
            return
        if key == keyboard.Key.f8:
            self.toggle_mouse_lock()
            return
        if key == keyboard.Key.end:
            print("\n[HOTKEY End] 正在安全退出...")
            self.stop_all()
            return

        if not self.recording or not self._is_war3_active():
            return

        kname = self._normalize_key(key)
        if kname and kname not in self.pressed_keys:
            self.pressed_keys.add(kname)
            with self.lock:
                self.events.append(f"K({kname})")

    def on_release(self, key):
        kname = self._normalize_key(key)
        if kname:
            self.pressed_keys.discard(kname)

    def pop_action_str(self) -> str:
        with self.lock:
            evs = self.events[:6]
            self.events.clear()
        if not evs:
            return "<|act|>idle<|/act|>"
        return "<|act|>" + ";".join(evs) + "<|/act|>"

    # --- 后台截屏与落盘线程 ---
    def capture_loop(self):
        os.makedirs(SAVE_ROOT, exist_ok=True)
        interval = 1.0 / FPS
        ep_idx = len([d for d in os.listdir(SAVE_ROOT) if d.startswith("ep_")])

        with mss.mss() as sct:
            while not self.should_exit:
                if not self.recording:
                    time.sleep(0.05)
                    continue

                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                ep_dir = os.path.join(SAVE_ROOT, f"ep_{ep_idx:03d}_{ts}")
                frames_dir = os.path.join(ep_dir, "frames")
                os.makedirs(frames_dir, exist_ok=True)
                log_path = os.path.join(ep_dir, "actions.jsonl")
                ep_idx += 1
                self.ep_count = ep_idx

                frame_id = 0
                print(f"[Episode] 保存至: {ep_dir}")

                with open(log_path, "a", encoding="utf-8") as f_log:
                    while self.recording and not self.should_exit:
                        if not win32gui.IsWindow(self.hwnd):
                            self.last_action = "War3窗口已关闭"
                            self.recording = False
                            break
                        if not self._is_war3_active():
                            self.last_action = "等待切回War3"
                            time.sleep(0.1)
                            continue

                        t_start = time.perf_counter()
                        x0, y0, w, h = get_client_region(self.hwnd)
                        if w <= 0 or h <= 0:
                            time.sleep(0.1)
                            continue
                        try:
                            raw = sct.grab({"left": x0, "top": y0, "width": w, "height": h})
                        except Exception as e:
                            self.last_action = "截屏异常"
                            print(f"[警告] 截屏失败: {e}")
                            time.sleep(0.2)
                            continue

                        sleep_left = interval - (time.perf_counter() - t_start)
                        if sleep_left > 0:
                            time.sleep(sleep_left)

                        action_str = self.pop_action_str()

                        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
                        img = img.resize(TARGET_SIZE, Image.Resampling.BILINEAR)
                        fname = f"{frame_id:05d}.jpg"
                        img.save(os.path.join(frames_dir, fname), quality=90)

                        rec = {
                            "frame_id": frame_id,
                            "image": f"frames/{fname}",
                            "action": action_str,
                            "client_wh": [w, h],
                        }
                        f_log.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        f_log.flush()

                        frame_id += 1
                        self.frame_count = frame_id
                        short_act = action_str.replace("<|act|>", "").replace("<|/act|>", "")
                        self.last_action = short_act
                        if frame_id % 10 == 0 or short_act != "idle":
                            print(f"  frame={frame_id:04d} | {action_str}")

                print(f"[Episode 结束] 共录制 {frame_id} 帧 ({frame_id / FPS:.1f} 秒)\n")


class FloatingButton:
    SIZE = 68

    def __init__(self, recorder: War3Recorder):
        self.recorder = recorder
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.configure(bg="#2E7D32")

        s = self.SIZE
        self.canvas = tk.Canvas(
            self.root, width=s, height=s,
            bg="#2E7D32", highlightthickness=0, cursor="hand2"
        )
        self.canvas.pack()

        # 外圈描边 + 圆形主体
        self.circle = self.canvas.create_oval(
            1, 1, s - 2, s - 2,
            fill="#2E7D32", outline="#FFFFFF", width=2
        )
        # 图标（录制中为白色方块，待机为白色圆点）
        self.icon_dot = self.canvas.create_oval(
            s // 2 - 7, 15, s // 2 + 7, 29,
            fill="#FFFFFF", outline=""
        )
        self.icon_stop = self.canvas.create_rectangle(
            s // 2 - 6, 16, s // 2 + 6, 28,
            fill="#FFFFFF", outline="", state="hidden"
        )
        # 底部文字（REC / 已录时长）
        self.text_item = self.canvas.create_text(
            s // 2, s - 20, text="REC",
            fill="#FFFFFF", font=("Segoe UI", 9, "bold")
        )

        # 右键菜单
        self.menu = tk.Menu(self.root, tearoff=0)
        self.menu.add_command(label="状态: 待机", state="disabled")
        self.menu.add_command(label="动作: -", state="disabled")
        self.menu.add_separator()
        self.menu.add_command(label="开始录制 (F7)", command=self._on_click_rec)
        self.menu.add_command(label="锁定鼠标到窗口 (F8)", command=self._on_click_lock_mouse)
        self.menu.add_command(label="退出 (End)", command=self._on_click_exit)

        # 事件绑定：左键单击切换录制、拖拽移动，右键弹出菜单
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_motion)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Button-3>", self._on_right_click)
        self.canvas.bind("<Enter>", self._on_enter)
        self.canvas.bind("<Leave>", self._on_leave)

        self._hover = False
        self._dragging = False
        self._press_x_root = 0
        self._press_y_root = 0
        self._win_x = 0
        self._win_y = 0

        # 默认停靠在 War3 窗口右上角外侧（并保证在屏幕可见范围内）
        self.root.update_idletasks()
        x0, y0, w, h = get_client_region(recorder.hwnd)
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        pos_x = max(12, min(screen_w - s - 12, x0 + w + 12))
        pos_y = max(12, min(screen_h - s - 12, y0 + 12))
        self.root.geometry(f"{s}x{s}+{pos_x}+{pos_y}")

        # 用 Win32 SetWindowRgn 裁剪为纯圆形（避免 -transparentcolor 与截屏排除冲突导致看不见）
        self.root.update()
        top_hwnd = win32gui.GetParent(self.root.winfo_id()) or self.root.winfo_id()
        hrgn = gdi32.CreateEllipticRgn(0, 0, s + 1, s + 1)
        if hrgn:
            user32.SetWindowRgn(top_hwnd, hrgn, True)

        # 告诉 Windows 截屏 API 排除该悬浮球（拖进游戏画面内也不会被录进训练集）
        user32.SetWindowDisplayAffinity(top_hwnd, WDA_EXCLUDEFROMCAPTURE)
        self.root.lift()
        print(f"悬浮球已启动，位置: ({pos_x}, {pos_y})，左键点击录制/拖拽移动，右键退出。")

        self._refresh_ui()

    def _on_enter(self, _event):
        self._hover = True
        self._update_colors()

    def _on_leave(self, _event):
        self._hover = False
        self._update_colors()

    def _on_press(self, event):
        self._dragging = False
        self._press_x_root = event.x_root
        self._press_y_root = event.y_root
        self._win_x = self.root.winfo_x()
        self._win_y = self.root.winfo_y()

    def _on_motion(self, event):
        dx = event.x_root - self._press_x_root
        dy = event.y_root - self._press_y_root
        if not self._dragging and math.hypot(dx, dy) > 5:
            self._dragging = True
        if self._dragging:
            self.root.geometry(f"+{self._win_x + dx}+{self._win_y + dy}")

    def _on_release(self, _event):
        if not self._dragging:
            self._on_click_rec()
        self._dragging = False

    def _on_right_click(self, event):
        secs = self.recorder.frame_count / FPS
        state_str = f"录制中 ({secs:.1f}s / {self.recorder.frame_count}帧)" if self.recorder.recording else "待机"
        self.menu.entryconfigure(0, label=f"状态: {state_str}")
        self.menu.entryconfigure(1, label=f"动作: {self.recorder.last_action[:20]}")
        self.menu.entryconfigure(3, label="停止录制 (F7)" if self.recorder.recording else "开始录制 (F7)")
        self.menu.entryconfigure(4, label="解锁鼠标 (F8)" if self.recorder.mouse_locked else "锁定鼠标到窗口 (F8)")
        self.menu.tk_popup(event.x_root, event.y_root)

    def _on_click_rec(self):
        self.recorder.toggle_recording(refocus_war3=True)

    def _on_click_lock_mouse(self):
        self.recorder.toggle_mouse_lock()
        if self.recorder.mouse_locked:
            try:
                win32gui.SetForegroundWindow(self.recorder.hwnd)
            except Exception:
                pass

    def _on_click_exit(self):
        self.recorder.stop_all()

    def _update_colors(self):
        if self.recorder.recording:
            fill = "#E53935" if self._hover else "#C62828"
        else:
            fill = "#388E3C" if self._hover else "#2E7D32"
        self.canvas.configure(bg=fill)
        self.canvas.itemconfigure(self.circle, fill=fill)

    def _format_time(self, secs: float) -> str:
        total = int(secs)
        if total < 60:
            return f"{total}s"
        return f"{total // 60}:{total % 60:02d}"

    def _refresh_ui(self):
        if self.recorder.should_exit:
            self.root.destroy()
            return

        # 同步鼠标窗口锁定状态（切出 War3 会自动解锁，防止卡死鼠标）
        self.recorder.sync_cursor_clip()

        # 更新悬浮球屏幕区域，防止误录点击
        rx, ry = self.root.winfo_x(), self.root.winfo_y()
        self.recorder.overlay_rect = (rx, ry, rx + self.SIZE, ry + self.SIZE)

        self._update_colors()
        if self.recorder.recording:
            self.canvas.itemconfigure(self.icon_dot, state="hidden")
            self.canvas.itemconfigure(self.icon_stop, state="normal")
            secs = self.recorder.frame_count / FPS
            self.canvas.itemconfigure(self.text_item, text=self._format_time(secs))
        else:
            self.canvas.itemconfigure(self.icon_dot, state="normal")
            self.canvas.itemconfigure(self.icon_stop, state="hidden")
            self.canvas.itemconfigure(self.text_item, text="REC")

        self.root.after(50, self._refresh_ui)

    def run(self):
        self.root.mainloop()


def main():
    hwnd = find_war3_hwnd()
    if not hwnd:
        raise SystemExit("未找到正在运行的 War3.exe (Warcraft III) 窗口，请先打开游戏！")

    lock_war3_window(hwnd, WINDOW_CLIENT_SIZE)
    recorder = War3Recorder(hwnd)

    m_listener = mouse.Listener(on_move=recorder.on_move, on_click=recorder.on_click)
    k_listener = keyboard.Listener(on_press=recorder.on_press, on_release=recorder.on_release)
    cap_thread = threading.Thread(target=recorder.capture_loop, daemon=True)

    m_listener.start()
    k_listener.start()
    cap_thread.start()

    try:
        FloatingButton(recorder).run()
    finally:
        recorder.stop_all()
        user32.ClipCursor(None)
        m_listener.stop()
        k_listener.stop()
        cap_thread.join(timeout=1.0)
        print("录制器已安全关闭。")


if __name__ == "__main__":
    main()