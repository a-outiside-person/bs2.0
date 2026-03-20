import subprocess
import sys

def run_script(script_name):
    print(f"--- 正在恢复: {script_name} ---")
    try:
        subprocess.run(["conda", "run", "-n", "gpu_torch", "python", f"src/{script_name}"], check=True)
    except Exception as e:
        print(f"执行 {script_name} 失败: {e}")

if __name__ == "__main__":
    scripts_to_recover = [
        "fetch_hist_qfq.py",
        "fetch_dividends.py",
        "fetch_fundamentals.py",
        "fetch_macro.py"
    ]
    for script in scripts_to_recover:
        run_script(script)
    print("所有恢复任务执行完毕！")
