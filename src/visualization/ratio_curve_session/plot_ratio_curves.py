#!/usr/bin/env python3
"""
绘制噪声比例实验结果曲线

功能：
1. Recall@k / NDCG@k 随 ratio 变化的曲线（每个模型一条线）
2. 模型间斜率对比图
"""

import os
import json
import argparse
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from collections import defaultdict
from src.retrieval.result_entry_utils import has_target_entry, is_abstention_entry
from scipy import stats

# 设置中文字体支持（如果需要）
matplotlib.rcParams['font.family'] = ['DejaVu Sans', 'sans-serif']
matplotlib.rcParams['axes.unicode_minus'] = False

# 设置绘图风格
plt.style.use('seaborn-v0_8-whitegrid')


def parse_args():
    parser = argparse.ArgumentParser(description='Plot ratio experiment curves')
    parser.add_argument('--result_dir', type=str, default=None,
                        help='Directory containing retrieval logs')
    parser.add_argument('--input_csv', type=str, default=None,
                        help='Path to pre-aggregated CSV (overrides --result_dir)')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory to save plots')
    parser.add_argument('--granularity', type=str, default='session',
                        choices=['session', 'turn'],
                        help='Retrieval granularity')
    parser.add_argument('--metrics', type=str, nargs='+',
                        default=['recall_any@1', 'recall_any@3', 'recall_any@5', 'recall_any@10',
                                 'ndcg_any@1', 'ndcg_any@3', 'ndcg_any@5', 'ndcg_any@10'],
                        help='Metrics to plot')
    parser.add_argument('--figsize', type=float, nargs=2, default=[6.5, 4.5],
                        metavar=('WIDTH', 'HEIGHT'),
                        help='Figure size in inches (width height)')
    parser.add_argument('--font_scale', type=float, default=1.3,
                        help='Global font scaling factor')
    parser.add_argument('--dpi', type=int, default=300,
                        help='DPI for saved figures')
    parser.add_argument('--legend_side', type=str, default='right',
                        choices=['left', 'right'],
                        help='Legend placement for combined plots')
    parser.add_argument('--layout', type=str, default='2x2',
                        choices=['1x4', '2x2'],
                        help='Layout for combined plot: 1x4 (one row) or 2x2 (grid)')
    parser.add_argument('--use_big_titles', action='store_true',
                        help='Use big titles for metric groups with small subtitles for prompt settings')
    parser.add_argument('--output_format', type=str, default='png',
                        choices=['png', 'pdf', 'svg', 'eps'],
                        help='Output file format (default: png)')
    parser.add_argument('--save_csv', action='store_true',
                        help='Save aggregated results to CSV')
    return parser.parse_args()


def parse_directory_name(dirname):
    """
    解析目录名获取模型和噪声比例
    示例: flat-stella, flat-stella_noise0.05_random
    """
    # 匹配带噪声的目录
    noise_match = re.match(r'^(flat-[a-zA-Z0-9\-\.]+)_noise([0-9.]+)_(\w+)$', dirname)
    if noise_match:
        model = noise_match.group(1)
        ratio = float(noise_match.group(2))
        strategy = noise_match.group(3)
        return model, ratio, strategy

    # 匹配基线目录（无噪声）
    baseline_match = re.match(r'^(flat-[a-zA-Z0-9\-\.]+)$', dirname)
    if baseline_match:
        model = baseline_match.group(1)
        return model, 0.0, 'none'

    return None, None, None


def parse_filename(filename):
    """
    解析文件名获取 prompt 设置
    示例: ratio_exp_flat-stella_r0.0_no_prompt_retrievallog_baseline_flat-stella
    """
    if 'with_prompt' in filename:
        return True
    elif 'no_prompt' in filename:
        return False
    return None


def apply_plot_style(font_scale):
    base = 10.0
    plt.rcParams.update({
        'font.size': base * font_scale,
        'axes.titlesize': 12.0 * font_scale,
        'axes.labelsize': 11.0 * font_scale,
        'xtick.labelsize': 10.0 * font_scale,
        'ytick.labelsize': 10.0 * font_scale,
        'legend.fontsize': 9.0 * font_scale,
        'lines.linewidth': 2.2,
        'lines.markersize': 8.0,
        'axes.linewidth': 1.0,
        'grid.alpha': 0.2,
    })


def format_metric_label(metric):
    """Convert metric keys into publication-friendly labels."""
    match = re.match(r'^(.*)@(\d+)$', metric)
    base, k = (metric, None) if match is None else match.groups()
    name_map = {
        'ndcg_any': 'NDCG',
        'recall_any': 'Recall',
        'recall_all': 'Recall All',
        'noise_in_top': 'Noise in Top',
        'noise_highest_rank': 'First-Noise Rank',
    }
    base_label = name_map.get(base, base.replace('_', ' ').title())
    if base == 'noise_highest_rank':
        return base_label
    if k is None:
        return base_label
    return f'{base_label}@{k}'


def style_axis(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(True, alpha=0.2)


def load_metrics_from_file(filepath, granularity):
    """
    加载单个结果文件并计算平均指标
    """
    metrics_sum = defaultdict(float)
    count = 0

    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                entry = json.loads(line.strip())
                # 跳过 abstention 样本
                if is_abstention_entry(entry):
                    continue
                if not has_target_entry(entry):
                    continue

                metrics = entry.get('retrieval_results', {}).get('metrics', {}).get(granularity, {})
                for k, v in metrics.items():
                    if v is not None and isinstance(v, (int, float)):
                        metrics_sum[k] += v
                count += 1
            except json.JSONDecodeError:
                continue

    if count > 0:
        return {k: v / count for k, v in metrics_sum.items()}, count
    return {}, 0


def collect_all_results(result_dir, granularity):
    """
    收集所有实验结果
    返回: DataFrame with columns [model, ratio, use_prompt, metric1, metric2, ...]
    """
    results = []

    for dirname in os.listdir(result_dir):
        dirpath = os.path.join(result_dir, dirname)
        if not os.path.isdir(dirpath):
            continue

        model, ratio, strategy = parse_directory_name(dirname)
        if model is None:
            continue

        # 查找 session 子目录
        session_dir = os.path.join(dirpath, granularity)
        if not os.path.isdir(session_dir):
            continue

        # 遍历结果文件
        for filename in os.listdir(session_dir):
            if not filename.startswith('ratio_exp_'):
                continue

            filepath = os.path.join(session_dir, filename)
            use_prompt = parse_filename(filename)
            if use_prompt is None:
                continue

            metrics, count = load_metrics_from_file(filepath, granularity)
            if count > 0:
                row = {
                    'model': model,
                    'ratio': ratio,
                    'use_prompt': use_prompt,
                    'sample_count': count,
                    **metrics
                }
                results.append(row)
                print(f"Loaded: {model}, ratio={ratio}, prompt={use_prompt}, samples={count}")

    return pd.DataFrame(results)


def get_model_display_name(model):
    """获取模型显示名称"""
    name_map = {
        'flat-stella': 'Stella-1.5B',
        'flat-gte': 'GTE-Qwen2-7B',
        'flat-gte-qwen1.5': 'GTE-Qwen1.5-7B',
        'flat-qwen3': 'Qwen3-Embedding-8B',
        'flat-qwen3-4b': 'Qwen3-Embedding-4B',
        'flat-qwen3-0.6b': 'Qwen3-Embedding-0.6B',
    }
    return name_map.get(model, model)


def get_model_color(model):
    """获取模型颜色"""
    color_map = {
        'flat-stella': '#1f77b4',      # 蓝色
        'flat-gte': '#ff7f0e',          # 橙色
        'flat-gte-qwen1.5': '#2ca02c',  # 绿色
        'flat-qwen3': '#d62728',        # 红色
        'flat-qwen3-4b': '#9467bd',     # 紫色
        'flat-qwen3-0.6b': '#8c564b',   # 棕色
    }
    return color_map.get(model, '#333333')


def get_model_marker(model):
    """获取模型标记"""
    marker_map = {
        'flat-stella': 'o',
        'flat-gte': 's',
        'flat-gte-qwen1.5': '^',
        'flat-qwen3': 'D',
        'flat-qwen3-4b': 'v',
        'flat-qwen3-0.6b': 'p',
    }
    return marker_map.get(model, 'o')


def plot_metric_lines(ax, plot_df, metric, markersize=8):
    models = sorted(plot_df['model'].unique())
    for model in models:
        model_df = plot_df[plot_df['model'] == model].sort_values('ratio')
        ratios = model_df['ratio'].values * 100  # 转换为百分比
        values = model_df[metric].values

        ax.plot(ratios, values,
                marker=get_model_marker(model),
                color=get_model_color(model),
                label=get_model_display_name(model),
                linewidth=2,
                markersize=markersize)


def plot_metric_curves(df, metric, output_dir, use_prompt=None, figsize=(6.5, 4.5), dpi=300, output_format='png'):
    """
    绘制单个指标随 ratio 变化的曲线
    """
    if metric not in df.columns:
        print(f"Warning: metric {metric} not found in data")
        return

    # 筛选数据
    if use_prompt is not None:
        plot_df = df[df['use_prompt'] == use_prompt].copy()
        prompt_suffix = 'with_prompt' if use_prompt else 'no_prompt'
        title_suffix = ' (w/ prompt)' if use_prompt else ' (w/o prompt)'
    else:
        plot_df = df.copy()
        prompt_suffix = 'all'
        title_suffix = ''

    if plot_df.empty:
        print(f"Warning: no data for metric {metric}")
        return

    fig, ax = plt.subplots(figsize=figsize)

    plot_metric_lines(ax, plot_df, metric)

    metric_label = format_metric_label(metric)
    ax.set_xlabel('Noise Ratio (%)')
    ax.set_ylabel(metric_label)
    ax.set_title(f'{metric_label} vs Noise Ratio{title_suffix}')
    ax.legend(loc='best', frameon=False)
    style_axis(ax)

    # 设置 x 轴刻度
    ax.set_xticks([0, 1, 2, 5, 10, 15])

    plt.tight_layout()

    # 保存图片
    output_path = os.path.join(output_dir, f'{metric}_{prompt_suffix}.{output_format}')
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_all_metrics_grid(df, metrics, output_dir, use_prompt=None, figsize=(6.5, 4.5), dpi=300, output_format='png'):
    """
    绘制多个指标的网格图
    """
    if use_prompt is not None:
        plot_df = df[df['use_prompt'] == use_prompt].copy()
        prompt_suffix = 'with_prompt' if use_prompt else 'no_prompt'
        title_suffix = ' (w/ prompt)' if use_prompt else ' (w/o prompt)'
    else:
        plot_df = df.copy()
        prompt_suffix = 'all'
        title_suffix = ''

    # 过滤存在的指标
    available_metrics = [m for m in metrics if m in plot_df.columns]
    if not available_metrics:
        print("No available metrics to plot")
        return

    n_metrics = len(available_metrics)
    n_cols = 2
    n_rows = (n_metrics + 1) // 2

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(figsize[0] * n_cols, figsize[1] * n_rows))
    axes = axes.flatten() if n_metrics > 1 else [axes]

    models = sorted(plot_df['model'].unique())

    for idx, metric in enumerate(available_metrics):
        ax = axes[idx]

        plot_metric_lines(ax, plot_df, metric, markersize=6)

        metric_label = format_metric_label(metric)
        ax.set_xlabel('Noise Ratio (%)')
        ax.set_ylabel(metric_label)
        ax.set_title(metric_label)
        style_axis(ax)
        ax.set_xticks([0, 1, 2, 5, 10, 15])

    # 只在第一个子图显示图例
    axes[0].legend(loc='best', frameon=False)

    # 隐藏多余的子图
    for idx in range(len(available_metrics), len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle(f'Retrieval Metrics vs Noise Ratio{title_suffix}', fontsize=14, y=1.02)
    plt.tight_layout()

    output_path = os.path.join(output_dir, f'all_metrics_grid_{prompt_suffix}.{output_format}')
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_combined_row(df, output_dir, figsize=(6.5, 4.5), dpi=300, legend_side='right', layout='2x2', use_big_titles=False, output_format='png'):
    required_metrics = ['ndcg_any@5', 'noise_highest_rank@5']
    missing = [m for m in required_metrics if m not in df.columns]
    if missing:
        print(f"Warning: combined plot skipped, missing metrics: {', '.join(missing)}")
        return

    if use_big_titles and layout == '1x4':
        # 1x4 with big titles: 按列排列 (前两个NDCG，后两个Noise)
        order = [
            ('ndcg_any@5', False),
            ('ndcg_any@5', True),
            ('noise_highest_rank@5', False),
            ('noise_highest_rank@5', True),
        ]
    else:
        # 默认排列
        order = [
            ('ndcg_any@5', False),
            ('ndcg_any@5', True),
            ('noise_highest_rank@5', False),
            ('noise_highest_rank@5', True),
        ]

    # 根据 layout 参数设置布局
    if layout == '1x4':
        if use_big_titles:
            # 为大标题留出更多空间
            fig, axes = plt.subplots(1, 4, figsize=(figsize[0] * 4, figsize[1] * 1.25))
        else:
            fig, axes = plt.subplots(1, 4, figsize=(figsize[0] * 4, figsize[1]))
        bbox_anchor = (0.90, 0.5)
        tight_rect = (0, 0, 0.92, 1) if not use_big_titles else (0, 0, 0.92, 0.92)
    else:  # 2x2
        fig, axes = plt.subplots(2, 2, figsize=(figsize[0] * 2, figsize[1] * 2))
        bbox_anchor = (0.88, 0.5)
        tight_rect = (0, 0, 0.88, 1)

    axes = axes.flatten()

    for idx, (ax, (metric, use_prompt)) in enumerate(zip(axes, order)):
        plot_df = df[df['use_prompt'] == use_prompt].copy()
        if plot_df.empty:
            ax.set_visible(False)
            continue

        plot_metric_lines(ax, plot_df, metric)

        metric_label = format_metric_label(metric)

        # 设置标题
        if use_big_titles:
            # 只显示小标题 (w/o prompt 或 w/ prompt)
            small_title = 'w/ prompt' if use_prompt else 'w/o prompt'
            ax.set_title(small_title, fontsize=plt.rcParams['axes.titlesize'] * 0.85)
        else:
            # 显示完整标题
            title_suffix = ' (w/ prompt)' if use_prompt else ' (w/o prompt)'
            ax.set_title(f'{metric_label}{title_suffix}')

        ax.set_xlabel('Noise Ratio (%)')
        ax.set_ylabel(metric_label)
        ax.set_xticks([0, 1, 2, 5, 10, 15])
        style_axis(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    if legend_side == 'left':
        fig.legend(handles, labels, loc='center right', bbox_to_anchor=(0.06, 0.5), frameon=False, borderaxespad=0.0)
        plt.tight_layout(rect=(0.12, 0, 1, 1))
    else:
        fig.legend(handles, labels, loc='center left', bbox_to_anchor=bbox_anchor, frameon=False, borderaxespad=0.0)
        plt.tight_layout(rect=tight_rect)

    # 添加大标题 (仅在 use_big_titles=True 时，在 tight_layout 之后)
    if use_big_titles:
        if layout == '1x4':
            # 在前两个子图上方添加 NDCG@5 大标题
            fig.text(0.23, 0.90, 'NDCG@5', ha='center', va='bottom',
                    fontsize=plt.rcParams['axes.titlesize'] * 1.2, fontweight='bold')
            # 在后两个子图上方添加 First-Noise Rank 大标题
            fig.text(0.69, 0.90, 'First-Noise Rank', ha='center', va='bottom',
                    fontsize=plt.rcParams['axes.titlesize'] * 1.2, fontweight='bold')
        elif layout == '2x2':
            # 可选：为 2x2 也添加大标题
            pass

    output_path = os.path.join(output_dir, f'combined_row_ndcg5_first_noise_rank_{layout}.{output_format}')
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def calculate_slopes(df, metric):
    """
    计算每个模型的斜率（使用线性回归）
    """
    slopes = {}
    for model in df['model'].unique():
        model_df = df[df['model'] == model].sort_values('ratio')
        if len(model_df) < 2:
            continue

        ratios = model_df['ratio'].values * 100  # 转换为百分比
        values = model_df[metric].values
        if len(set(ratios)) < 2:
            continue

        # 线性回归
        slope, intercept, r_value, p_value, std_err = stats.linregress(ratios, values)
        slopes[model] = {
            'slope': slope,
            'intercept': intercept,
            'r_squared': r_value ** 2,
            'p_value': p_value,
            'std_err': std_err
        }

    return slopes


def plot_slope_comparison(df, metrics, output_dir, use_prompt=None, figsize=(6.5, 4.5), dpi=300, output_format='png'):
    """
    绘制模型间斜率对比图
    """
    if use_prompt is not None:
        plot_df = df[df['use_prompt'] == use_prompt].copy()
        prompt_suffix = 'with_prompt' if use_prompt else 'no_prompt'
        title_suffix = ' (w/ prompt)' if use_prompt else ' (w/o prompt)'
    else:
        plot_df = df.copy()
        prompt_suffix = 'all'
        title_suffix = ''

    # 选择关键指标
    key_metrics = [m for m in ['recall_any@1', 'recall_any@5', 'recall_any@10', 'ndcg_any@5'] if m in metrics]

    if not key_metrics:
        key_metrics = metrics[:4]

    fig, axes = plt.subplots(1, len(key_metrics), figsize=(figsize[0] * len(key_metrics), figsize[1]))
    if len(key_metrics) == 1:
        axes = [axes]

    for idx, metric in enumerate(key_metrics):
        ax = axes[idx]
        slopes = calculate_slopes(plot_df, metric)

        if not slopes:
            continue

        models = list(slopes.keys())
        slope_values = [slopes[m]['slope'] for m in models]
        colors = [get_model_color(m) for m in models]
        display_names = [get_model_display_name(m) for m in models]

        # 按斜率排序
        sorted_idx = np.argsort(slope_values)
        models = [models[i] for i in sorted_idx]
        slope_values = [slope_values[i] for i in sorted_idx]
        colors = [colors[i] for i in sorted_idx]
        display_names = [display_names[i] for i in sorted_idx]

        bars = ax.barh(range(len(models)), slope_values, color=colors, alpha=0.8)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels(display_names)
        ax.set_xlabel('Slope (per 1% noise)')
        ax.set_title(format_metric_label(metric))
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        style_axis(ax)

        # 添加数值标签
        for i, (bar, val) in enumerate(zip(bars, slope_values)):
            ax.text(val, i, f'{val:.4f}', va='center', ha='left' if val >= 0 else 'right', fontsize=9)

    plt.suptitle(f'Performance Degradation Slope Comparison{title_suffix}', fontsize=14, y=1.02)
    plt.tight_layout()

    output_path = os.path.join(output_dir, f'slope_comparison_{prompt_suffix}.{output_format}')
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_slope_heatmap(df, metrics, output_dir, use_prompt=None, figsize=(6.5, 4.5), dpi=300, output_format='png'):
    """
    绘制斜率热力图
    """
    if use_prompt is not None:
        plot_df = df[df['use_prompt'] == use_prompt].copy()
        prompt_suffix = 'with_prompt' if use_prompt else 'no_prompt'
        title_suffix = ' (w/ prompt)' if use_prompt else ' (w/o prompt)'
    else:
        plot_df = df.copy()
        prompt_suffix = 'all'
        title_suffix = ''

    # 计算所有指标的斜率
    available_metrics = [m for m in metrics if m in plot_df.columns]
    models = sorted(plot_df['model'].unique())

    slope_matrix = np.zeros((len(models), len(available_metrics)))

    for j, metric in enumerate(available_metrics):
        slopes = calculate_slopes(plot_df, metric)
        for i, model in enumerate(models):
            if model in slopes:
                slope_matrix[i, j] = slopes[model]['slope']

    fig, ax = plt.subplots(figsize=(max(figsize[0] * 1.5, 8), max(figsize[1], 4.5)))

    im = ax.imshow(slope_matrix, cmap='RdYlGn', aspect='auto')

    ax.set_xticks(range(len(available_metrics)))
    ax.set_xticklabels([format_metric_label(m) for m in available_metrics], rotation=45, ha='right')
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([get_model_display_name(m) for m in models])

    # 添加数值标签
    for i in range(len(models)):
        for j in range(len(available_metrics)):
            text = ax.text(j, i, f'{slope_matrix[i, j]:.4f}',
                           ha='center', va='center', fontsize=8,
                           color='white' if abs(slope_matrix[i, j]) > 0.002 else 'black')

    plt.colorbar(im, ax=ax, label='Slope (per 1% noise)')
    ax.set_title(f'Performance Degradation Slopes{title_suffix}', fontsize=14)

    plt.tight_layout()

    output_path = os.path.join(output_dir, f'slope_heatmap_{prompt_suffix}.{output_format}')
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def main():
    args = parse_args()
    apply_plot_style(args.font_scale)

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    if args.input_csv:
        if not os.path.exists(args.input_csv):
            raise FileNotFoundError(f"CSV not found: {args.input_csv}")
        print(f"Loading aggregated results from CSV: {args.input_csv}")
        df = pd.read_csv(args.input_csv)
    else:
        if not args.result_dir:
            raise ValueError("Either --input_csv or --result_dir must be provided.")
        print("Collecting results...")
        df = collect_all_results(args.result_dir, args.granularity)

    if df.empty:
        print("No results found!")
        return

    if 'use_prompt' not in df.columns and 'use_query_prompt' in df.columns:
        df = df.rename(columns={'use_query_prompt': 'use_prompt'})

    print(f"\nTotal entries: {len(df)}")
    print(f"Models: {df['model'].unique().tolist()}")
    print(f"Ratios: {sorted(df['ratio'].unique().tolist())}")

    # 保存 CSV
    if args.save_csv:
        csv_path = os.path.join(args.output_dir, 'aggregated_results.csv')
        df.to_csv(csv_path, index=False, float_format='%.6f')
        print(f"Saved CSV: {csv_path}")

    # 绘制曲线图（分别针对 with_prompt 和 no_prompt）
    for use_prompt in [True, False]:
        print(f"\n=== Plotting for use_prompt={use_prompt} ===")

        # 单个指标曲线
        for metric in args.metrics:
            plot_metric_curves(df, metric, args.output_dir, use_prompt, figsize=tuple(args.figsize), dpi=args.dpi, output_format=args.output_format)

        # 网格图
        plot_all_metrics_grid(df, args.metrics, args.output_dir, use_prompt, figsize=tuple(args.figsize), dpi=args.dpi, output_format=args.output_format)

        # 斜率对比
        plot_slope_comparison(df, args.metrics, args.output_dir, use_prompt, figsize=tuple(args.figsize), dpi=args.dpi, output_format=args.output_format)

        # 斜率热力图
        plot_slope_heatmap(df, args.metrics, args.output_dir, use_prompt, figsize=tuple(args.figsize), dpi=args.dpi, output_format=args.output_format)

    plot_combined_row(df, args.output_dir, figsize=tuple(args.figsize), dpi=args.dpi,
                      legend_side=args.legend_side, layout=args.layout, use_big_titles=args.use_big_titles, output_format=args.output_format)

    print("\nDone!")


if __name__ == '__main__':
    main()
