import ctypes
from ctypes import wintypes
import glob
import json
import os
import re
import time

import pydirectinput
import win32con
import win32gui
import win32process

# ================= 配置区 =================
TARGET_EXE = "war3.exe"
TARGET_CLASS = "Warcraft III"
WINDOW_CLIENT_SIZE = (2240, 1680) # 固定 4:3 客户区尺寸（560x420 的精确 4 倍）；设为 None 则自动适配屏幕最大 4:3
SAVE_ROOT = os.path.join("data", "raw")
FPS = 5
MAX_SECONDS = 10            # 默认回放 10 秒做闭环校验
SKIP_LEADING_IDLE = True    # 自动跳过开头纯发呆帧，立刻看到有效操作
# ==========================================

# 缩短 pydirectinput 默认间隔，避免单帧多动作超时
pydirectinput.PAUSE = 0.01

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

PAT_CLICK = re.compile(r"^([LR])\((\d+),(\d+)\)$")
PAT_DRAG = re.compile(r"^D\((\d+),(\d+),(\d+),(\d+)\)$")
PAT_KEY = re.compile(r"^K\(([a-z0-9]+)\)$")
IDLE_ACT = "<|act|>idle<|/act|>"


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


def find_latest_log() -> str:
    logs = sorted(glob.glob(os.path.join(SAVE_ROOT, "ep_*", "actions.jsonl")))
    if not logs:
        raise SystemExit(f"未在 {SAVE_ROOT} 下找到任何 actions.jsonl。")
    return logs[-1]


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


def norm_to_screen(nx: int, ny: int, region):
    x0, y0, w, h = region
    sx = x0 + int(round(nx / 1000.0 * w))
    sy = y0 + int(round(ny / 1000.0 * h))
    return sx, sy


def is_stop_pressed() -> bool:
    # VK_END = 0x23，最高优先级紧急中止
    return bool(ctypes.windll.user32.GetAsyncKeyState(0x23) & 0x8000)


def execute_action(action_str: str, region):
    body = action_str.replace("<|act|>", "").replace("<|/act|>", "").strip()
    if not body or body == "idle":
        return

    for token in body.split(";"):
        token = token.strip()
        if not token:
            continue

        m_click = PAT_CLICK.match(token)
        if m_click:
            btn_code, nx, ny = m_click.group(1), int(m_click.group(2)), int(m_click.group(3))
            sx, sy = norm_to_screen(nx, ny, region)
            ctypes.windll.user32.SetCursorPos(sx, sy)
            time.sleep(0.01)
            pydirectinput.click(button="left" if btn_code == "L" else "right")
            continue

        m_drag = PAT_DRAG.match(token)
        if m_drag:
            x1, y1, x2, y2 = map(int, m_drag.groups())
            sx1, sy1 = norm_to_screen(x1, y1, region)
            sx2, sy2 = norm_to_screen(x2, y2, region)
            ctypes.windll.user32.SetCursorPos(sx1, sy1)
            time.sleep(0.01)
            pydirectinput.mouseDown(button="left")
            time.sleep(0.03)
            ctypes.windll.user32.SetCursorPos(sx2, sy2)
            time.sleep(0.02)
            pydirectinput.mouseUp(button="left")
            continue

        m_key = PAT_KEY.match(token)
        if m_key:
            key_name = m_key.group(1)
            pydirectinput.press(key_name)


def main():
    hwnd = find_war3_hwnd()
    if not hwnd:
        raise SystemExit("未找到正在运行的 War3.exe (Warcraft III) 窗口，请先打开游戏。")

    lock_war3_window(hwnd, WINDOW_CLIENT_SIZE)

    log_path = find_latest_log()
    with open(log_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    start_idx = 0
    if SKIP_LEADING_IDLE:
        for idx, rec in enumerate(records):
            if rec.get("action") != IDLE_ACT:
                start_idx = idx
                break

    slice_recs = records[start_idx : start_idx + FPS * MAX_SECONDS]
    print(f"加载日志: {log_path}")
    print(f"从第 {start_idx} 帧起回放 {len(slice_recs)} 帧 ({len(slice_recs) / FPS:.1f} 秒)")
    print("安全保护：切出 War3 窗口或按 [End] 将立刻中止回放。")
    print("请在 3 秒内切回 War3 游戏窗口...")
    for i in range(3, 0, -1):
        print(f"  {i}...")
        time.sleep(1)

    interval = 1.0 / FPS
    try:
        for rec in slice_recs:
            if is_stop_pressed():
                print("\n[中止] 检测到 End 键，已安全退出回放。")
                break
            if win32gui.GetForegroundWindow() != hwnd:
                print("\n[中止] War3 已失去焦点，已安全停止回放。")
                break

            t0 = time.perf_counter()
            region = get_client_region(hwnd)
            act = rec["action"]
            if act != IDLE_ACT:
                print(f"  回放 frame={rec['frame_id']:04d} | {act}")
                execute_action(act, region)

            left = interval - (time.perf_counter() - t0)
            if left > 0:
                time.sleep(left)
    finally:
        # 兜底松开左键，防止在拖拽中途按 End 导致鼠标卡住
        pydirectinput.mouseUp(button="left")

    print("回放测试结束。")


if __name__ == "__main__":
    main()