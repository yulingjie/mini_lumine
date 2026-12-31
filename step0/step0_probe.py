import ctypes
from ctypes import wintypes
import os
import time

import mss
from PIL import Image
import win32gui
import win32process

TARGET_EXE = "war3.exe"
TARGET_CLASS = "Warcraft III"

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.QueryFullProcessImageNameW.argtypes = [
    wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)
]
kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.CloseHandle.restype = wintypes.BOOL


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


hwnd = find_war3_hwnd()
if not hwnd:
    raise SystemExit("未找到 War3.exe (Warcraft III) 窗口，请确认游戏已打开。")

print(f"已锁定 War3 窗口 HWND={hwnd}，请在 3 秒内切回 War3 游戏窗口（不要最小化）...")
for i in range(3, 0, -1):
    print(f"  {i}...")
    time.sleep(1)

if win32gui.IsIconic(hwnd):
    raise SystemExit("失败：War3 当前处于最小化状态，无法截屏。")

l, t, r, b = win32gui.GetClientRect(hwnd)
x0, y0 = win32gui.ClientToScreen(hwnd, (l, t))
w, h = r - l, b - t
is_fg = (win32gui.GetForegroundWindow() == hwnd)
print(f"客户区位置=({x0}, {y0}), 尺寸={w}x{h}, 当前在前台={is_fg}")

with mss.mss() as sct:
    raw = sct.grab({"left": x0, "top": y0, "width": w, "height": h})
    img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")

# 自动检测是不是纯黑屏
max_pixel = max(hi for _, hi in img.getextrema())
print(f"截屏完成！最大像素亮度={max_pixel} ({'疑似黑屏！' if max_pixel == 0 else '画面有内容'})")

img.save("probe_orig.jpg")
# 针对 1183x835 (~1.42) 比例生成两档 28 的整数倍尺寸做清晰度对比
for sw, sh in [(448, 308), (560, 392)]:
    resized = img.resize((sw, sh), Image.Resampling.BILINEAR)
    fname = f"probe_{sw}x{sh}.jpg"
    resized.save(fname)
    print(f"已保存: {fname} ({(sw // 28) * (sh // 28)} 视觉 Token)")