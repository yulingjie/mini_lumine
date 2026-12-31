import ctypes
from ctypes import wintypes
import os
import win32gui
import win32process

# 开启高 DPI 感知，拿到真实物理像素尺寸
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass

# 声明 64 位安全的 Win32 API，通过 PID 反查 .exe 文件名
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.QueryFullProcessImageNameW.argtypes = [
    wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)
]
kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.CloseHandle.restype = wintypes.BOOL

def get_exe_name(pid):
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    hproc = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not hproc:
        return "<需管理员权限>"
    try:
        buf = ctypes.create_unicode_buffer(260)
        size = wintypes.DWORD(260)
        if kernel32.QueryFullProcessImageNameW(hproc, 0, buf, ctypes.byref(size)):
            return os.path.basename(buf.value)
        return "<未知>"
    finally:
        kernel32.CloseHandle(hproc)

print(f"{'HWND':>10s} | {'PID':>6s} | {'进程 (.exe)':22s} | {'窗口类名':20s} | {'客户区尺寸':11s} | 标题")
print("-" * 105)

def enum_cb(hwnd, _):
    if not win32gui.IsWindowVisible(hwnd):
        return
    l, t, r, b = win32gui.GetClientRect(hwnd)
    w, h = r - l, b - t
    if w < 300 or h < 200:  # 过滤掉小弹窗、托盘和隐藏窗口
        return
    _, pid = win32process.GetWindowThreadProcessId(hwnd)
    exe = get_exe_name(pid)
    cls = win32gui.GetClassName(hwnd)
    title = win32gui.GetWindowText(hwnd)
    print(f"{hwnd:10d} | {pid:6d} | {exe:22s} | {cls:20s} | {w:4d}x{h:<6d} | {title}")

win32gui.EnumWindows(enum_cb, None)