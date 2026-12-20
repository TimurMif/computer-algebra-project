"""Построение графика времени умножения по данным из benchmark.csv."""

import csv

import matplotlib.pyplot as plt

with open("benchmark.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

bits = [int(r["bits"]) for r in rows]
methods = ("school", "karatsuba", "toom-3", "fft")

fig, ax = plt.subplots(figsize=(12, 7))

for method in methods:
    times = [float(r[method]) for r in rows]
    ax.plot(bits, times, marker="o", label=method)

ax.set_xscale("log")
ax.set_yscale("log")

ax.set_xlabel("размер операндов, бит")
ax.set_ylabel("среднее время на умножение, мс")
ax.set_title("Сравнение методов умножения больших чисел")
ax.grid(True, which="both", alpha=0.3)
ax.legend()


ax.set_xticks(bits)
ax.set_xticklabels(bits, rotation=90, fontsize=9)

plt.tight_layout()
plt.savefig("images/benchmark.png", dpi=150)
plt.show()