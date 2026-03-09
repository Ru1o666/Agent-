from __future__ import annotations

import ast
import json
from datetime import datetime
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from langchain_core.tools import tool

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def _normalize_points(data: str | list) -> list[tuple[float, float]]:
    if isinstance(data, str):
        raw = data.strip()
        if not raw:
            raise ValueError("输入不能为空。")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = ast.literal_eval(raw)
    else:
        parsed = data

    if not isinstance(parsed, Iterable):
        raise ValueError("输入必须是点列表或 JSON 字符串。")

    points: list[tuple[float, float]] = []
    for item in parsed:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("每个数据点都必须是形如 (x, y) 的二元结构。")
        x, y = item
        points.append((float(x), float(y)))

    if len(points) < 2:
        raise ValueError("至少需要两个数据点才能做线性回归。")

    return points


def _infer_next_x(x_values: np.ndarray) -> float:
    if len(x_values) < 2:
        return float(x_values[-1] + 1)

    diffs = np.diff(x_values)
    if np.allclose(diffs, diffs[0]):
        return float(x_values[-1] + diffs[0])
    return float(x_values[-1] + 1)


def _calculate_weights(points: list[tuple[float, float]]) -> tuple[float, float, float]:
    x = np.array([point[0] for point in points], dtype=float)
    y = np.array([point[1] for point in points], dtype=float)

    design = np.column_stack([x, np.ones(len(x))])
    weights, *_ = np.linalg.lstsq(design, y, rcond=None)
    slope = float(weights[0])
    intercept = float(weights[1])
    next_x = _infer_next_x(x)
    return slope, intercept, next_x


def _render_plot(points: list[tuple[float, float]], slope: float, intercept: float, next_x: float, next_y: float) -> str:
    x = np.array([point[0] for point in points], dtype=float)
    y = np.array([point[1] for point in points], dtype=float)

    x_line = np.append(x, next_x)
    x_line.sort()
    y_line = slope * x_line + intercept

    plt.figure(figsize=(8, 5))
    plt.scatter(x, y, color="#2563eb", label="原始数据")
    plt.plot(x_line, y_line, color="#dc2626", label=f"拟合直线: y={slope:.4f}x+{intercept:.4f}")
    plt.scatter([next_x], [next_y], color="#16a34a", marker="x", s=120, label=f"预测点 ({next_x:.2f}, {next_y:.2f})")
    plt.title("线性回归拟合结果")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()

    filename = OUTPUT_DIR / f"linear_regression_result_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png"
    plt.savefig(filename, dpi=160)
    plt.close()
    return str(filename)


def run_linear_regression(data_points: str | list) -> dict[str, object]:
    points = _normalize_points(data_points)
    slope, intercept, next_x = _calculate_weights(points)
    next_y = slope * next_x + intercept
    plot_path = _render_plot(points, slope, intercept, next_x, next_y)

    return {
        "points": points,
        "slope": slope,
        "intercept": intercept,
        "next_x": next_x,
        "next_y": next_y,
        "equation": f"y = {slope:.4f}x + {intercept:.4f}",
        "plot_path": plot_path,
    }


@tool
def calculate(data_points: str) -> str:
    """对二维数据点做最小二乘线性回归，并预测下一个 x 的 y 值。输入必须是列表字符串或 JSON 字符串。"""
    result = run_linear_regression(data_points)

    return (
        f"拟合完成。\n"
        f"数据点: {result['points']}\n"
        f"线性方程: {result['equation']}\n"
        f"预测下一个 x = {result['next_x']:.4f} 时，y = {result['next_y']:.4f}\n"
        f"结果图已保存到: {result['plot_path']}"
    )
