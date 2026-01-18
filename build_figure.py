import pandas as pd
import matplotlib.pyplot as plt

# ================== 1. 读取文件 ==================
df = pd.read_csv("F:\SegFormer-master/all.csv")

# ================== 2. 重命名成论文表头 ==================
df.columns = [
    "itr",
    "mIoU (%)", "mAcc (%)", "aAcc (%)",
    "bg IoU", "bg Acc",
    "d1 IoU", "d1 Acc",
    "d2 IoU", "d2 Acc",
    "d3 IoU", "d3 Acc",
    "d4 IoU", "d4 Acc",
]

# ================== 3. 绘制折线图 ==================
plt.figure(figsize=(12, 6))

# 选择几个重要指标绘制，比如mIoU、mAcc、aAcc
plt.plot(df["itr"], df["d1 IoU"], marker='o', label="d1_IoU")
plt.plot(df["itr"], df["d2 IoU"], marker='s', label="d2_IoU")
plt.plot(df["itr"], df["d3 IoU"], marker='o', label="d3_IoU")
plt.plot(df["itr"], df["d4 IoU"], marker='s', label="d4_IoU")
# plt.plot(df["itr"], df["aAcc (%)"], marker='^', label="aAcc (%)")

plt.xlabel("Iteration")
plt.ylabel("IoU")
plt.title("Evaluation Metrics Over Iterations")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.savefig("segformer_eval_linechart.png", dpi=300)
plt.show()
