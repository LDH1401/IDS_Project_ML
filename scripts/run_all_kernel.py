"""Kernel Jupyter mà scripts/run_all.py dùng để chạy notebook: kernel IPython bình thường, chỉ không đọc file cấu hình
IPython nào.  (C6)

Kernel IPython thường đọc ipython_config.py và ipython_kernel_config.py ở thư mục profile (~/.ipython), ở
<venv>/etc/ipython, /usr/local/etc/ipython và /etc/ipython. Trên Google Colab, cấu hình có sẵn của máy đặt
kernel_class = google.colab._kernel.Kernel; kernel của venv không import được lớp này nên chết ngay khi khởi động
("Kernel died before replying to kernel_info"). Không đọc cấu hình cũng giúp notebook chạy như nhau trên mọi máy.
"""
import sys
from pathlib import Path

from ipykernel.kernelapp import IPKernelApp


class NoConfigKernelApp(IPKernelApp):
    def load_config_file(self, *args, **kwargs) -> None:
        """Không đọc file cấu hình nào. Tham số dòng lệnh (ví dụ -f <file kết nối>) vẫn dùng như thường."""


if __name__ == "__main__":
    # Như ipykernel_launcher: bỏ thư mục chứa file này khỏi sys.path; lúc khởi động kernel tự thêm thư mục làm việc
    # (thư mục của notebook).
    if sys.path and Path(sys.path[0]).resolve() == Path(__file__).resolve().parent:
        del sys.path[0]
    NoConfigKernelApp.launch_instance()
