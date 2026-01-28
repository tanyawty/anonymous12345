import os
import sys
import subprocess
from datetime import datetime

PANELS = [20, 30, 40]
HORIZONS = [5,10,15]
MODES = ["learn", "mech", "prior_residual"]
SEEDS = [1, 2, 3, 4, 5]

SCRIPT = "gp_mech_multitask_stgnn.py"
PANEL_MACRO = "panel_macro.csv"

ts = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_PATH = f"grid_run_raw_{ts}.txt"

def run_and_tee(cmd, log_path):
    """完全原样：子进程输出什么，就原样打印 + 原样追加写入 log"""
    with open(log_path, "a", encoding="utf-8") as f:
        p = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True,
        )
        for line in p.stdout:
            print(line, end="")   # 原样屏幕
            f.write(line)         # 原样文件
            f.flush()
        return p.wait()

# 写个头（只写一次）
with open(LOG_PATH, "w", encoding="utf-8") as f:
    f.write(f"# RAW LOG {ts}\n")

for N in PANELS:
    for h in HORIZONS:
        for mode in MODES:
            for seed in SEEDS:
                panel_prices = f"panel_{N}.csv"
                edges = f"edges_candidates_{N}.csv"

                # 缺文件就跳过（也写入日志，方便知道少了啥）
                required = [SCRIPT, panel_prices, PANEL_MACRO, edges]
                missing = [p for p in required if not os.path.exists(p)]
                if missing:
                    msg = f"\n===== SKIP N={N} h={h} mode={mode} seed={seed} missing={missing} =====\n"
                    print(msg, end="")
                    with open(LOG_PATH, "a", encoding="utf-8") as f:
                        f.write(msg)
                    continue

                # 这两行就是你想要的“类似 notebook 的标识”
                header = f"\n===== N={N} h={h} mode={mode} seed={seed} =====\n"
                print(header, end="")
                with open(LOG_PATH, "a", encoding="utf-8") as f:
                    f.write(header)

                cmd = [
                    sys.executable, "-u", SCRIPT,
                    "--panel_prices", panel_prices,
                    "--panel_macro", PANEL_MACRO,
                    "--edges", edges,
                    "--mode", mode,
                    "--horizon", str(h),
                    "--seed", str(seed),
                    "--weight_col", "w",             # 你默认用 w
                    "--default_weight", "1.0",       # 有些 mode/setting 用得到
                ]

                # 完全原样输出 & 追加写入 txt
                rc = run_and_tee(cmd, LOG_PATH)

                footer = f"\n===== END N={N} h={h} mode={mode} seed={seed} rc={rc} =====\n"
                print(footer, end="")
                with open(LOG_PATH, "a", encoding="utf-8") as f:
                    f.write(footer)

print("LOG saved to:", LOG_PATH)
