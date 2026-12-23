"""Render self-contained SVG figures from the audited benchmark summaries."""
import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

from vision_report import read_csv, write_csv

mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.spines.left': False, 'axes.edgecolor': '#c7d2df',
                     'axes.titleweight': 'semibold', 'axes.titlelocation': 'left', 'axes.titlepad': 16,
                     'axes.labelcolor': '#394a62', 'text.color': '#172a46', 'axes.axisbelow': True,
                     'xtick.color': '#394a62', 'ytick.color': '#394a62', 'grid.color': '#e0e6ee',
                     'svg.fonttype': 'none', 'svg.hashsalt': 'maomi-vision-20261223'})
TEAL, BLUE, GRAY, AMBER = '#087d71', '#2c62a2', '#7a8ca6', '#b36520'


def save(fig, path):
    fig.savefig(path, format='svg', bbox_inches='tight', pad_inches=.22, metadata={'Date': None})
    plt.close(fig)


def decode(rows, output):
    labels = {'opt:native': 'TurboJPEG · reused handle', 'opt:planar': 'TurboJPEG · YUV to RGBA',
              'opt:turbo': 'Maomi · TurboJPEG', 'opt:skia': 'Maomi · SkiaSharp',
              'opencv': 'OpenCV · Python', 'vips': 'libvips · Python', 'ref:imagesharp': 'ImageSharp',
              'opt:owned': 'Maomi · owned pixels'}
    data = sorted((r for r in rows if r['group'] == 'photo' and r['case'] in labels),
                  key=lambda r: float(r['fps']))
    fig, ax = plt.subplots(figsize=(9, 4.35))
    for i, row in enumerate(data):
        speed = float(row['fps'])
        low, high = float(row['min_fps']), float(row['max_fps'])
        color = TEAL if row['case'] == 'opt:turbo' else BLUE
        ax.barh(i, speed, height=.58, color=color)
        ax.errorbar(speed, i, xerr=([speed-low], [high-speed]), capsize=3, color='#182b41', lw=1)
        ax.annotate(f'{speed:,.0f}', (high, i), xytext=(7, 0), textcoords='offset points', va='center')
    ax.set_yticks(range(len(data)), [labels[r['case']] for r in data])
    ax.set_xlim(0, max(float(r['max_fps']) for r in data) * 1.15)
    ax.set_title('JPEG to RGBA · Intel 4P, four workers, 1,024 files')
    ax.set_xlabel('Images/s  ·  median and range of three runs')
    ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    ax.grid(axis='x')
    save(fig, output / 'jpeg-decode.svg')


def large(root, output):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4))
    for axis, name, title in zip(axes, ['intel', 'amd'], ['Intel · AVX2', 'AMD · AVX-512 enabled']):
        rows = read_csv(root / 'analysis' / f'{name}-sizes.csv')
        for version, label, color in [('base:rgba', 'RGBA baseline', GRAY), ('opt:rgba', 'RGBA optimized', TEAL),
                                      ('base:rgb', 'RGB baseline', AMBER), ('opt:rgb', 'RGB optimized', BLUE)]:
            values = sorted((int(r['height']), float(r['mean_service_ms'])) for r in rows
                            if r['group'] == 'large' and r['case'] == version)
            axis.plot([str(h) + 'p' for h, _ in values], [v for _, v in values],
                      label=label, color=color, marker='o', linewidth=2)
        axis.set_ylim(bottom=0)
        axis.set_title(title)
        axis.grid(axis='y')
    axes[0].set_ylabel('Milliseconds per image')
    fig.suptitle('Decoded pixels to 640 × 640 RGB NCHW · one worker', fontweight='bold', y=1.06)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc='lower center',
               frameon=False, bbox_to_anchor=(.5, -.1))
    save(fig, output / 'image-sizes.svg')


def concurrency(root, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    for path, label, color in [('intel', 'Intel 4P', TEAL), ('linux/amd-concurrency', 'AMD 4C', BLUE)]:
        rows = read_csv(root / path / 'summary.csv')
        rows = sorted((r for r in rows if r['group'] == 'photo' and r['case'] == 'opt:yolo-full'),
                      key=lambda r: int(r['workers']))
        for axis, key, title in zip(axes, ['fps', 'p95'], ['Images/s', 'P95 service time (ms)']):
            axis.plot([r['workers'] for r in rows], [float(r[key]) for r in rows],
                      marker='o', linewidth=2, label=label, color=color)
            axis.set_title(title)
            axis.set_xlabel('Workers')
            axis.grid(axis='y')
    for axis in axes:
        axis.set_ylim(bottom=0)
    axes[0].yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    axes[1].legend(frameon=False, loc='upper left')
    fig.suptitle('JPEG to YOLO input · 640 × 640, no inference', fontweight='bold', y=1.06)
    save(fig, output / 'image-workers.svg')


def round2(root, output):
    stem = 'vision-2026-12-23-round2'
    tables = []
    for directory in ('intel-4p', 'intel-4p-b', 'linux/amd', 'linux/amd-avx2'):
        rows = read_csv(root / directory / 'summary.csv')
        if len(rows) != 20 or any(row['rounds'] != '3' for row in rows):
            raise ValueError(f'Incomplete three-run matrix in {directory}')
        tables.extend(dict(directory=directory, **row) for row in rows)
    write_csv(output / f'{stem}.csv', tables)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    categories = [(size, mode) for size in ('224', '320', '640') for mode in ('rgb', 'rgba')]
    for axis, directory, title in zip(axes, ('intel-4p-b', 'linux/amd'), ('Intel · AVX2', 'AMD · AVX-512')):
        data = {(r['size'], r['case'].replace('pin-', '')): r for r in tables if r['directory'] == directory}
        for build, offset, color, label in [('base', -.18, GRAY, 'Baseline'), ('opt', .18, TEAL, 'Round 2')]:
            for i, (size, mode) in enumerate(categories):
                row = data[size, f'{build}:{mode}']
                value, low, high = (float(row[k]) for k in ('fps', 'min_fps', 'max_fps'))
                y = i + offset
                axis.barh(y, value, height=.31, color=color, label=label if i == 0 else None)
                axis.errorbar(value, y, xerr=([value - low], [high - value]), capsize=2, color='#182b41', lw=1)
                axis.annotate(f'{value:,.0f}', (high, y), xytext=(5, 0), textcoords='offset points',
                              va='center', fontsize=9)
        axis.set_title(title)
        axis.set_xlim(0, 12600)
        axis.set_xticks([0, 3000, 6000, 9000, 12000])
        axis.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        axis.set_xlabel('Images/s · median and range of three runs')
        axis.grid(axis='x')
    axes[0].set_yticks(range(len(categories)), [f'{size} · {mode.upper()}' for size, mode in categories])
    axes[0].invert_yaxis()
    fig.suptitle('Decoded pixels to RGB NCHW · one worker, 512 photos', fontweight='bold', y=1.06)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc='lower center',
               frameon=False, bbox_to_anchor=(.5, -.11))
    save(fig, output / f'{stem}.svg')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--round2', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.round2:
        round2(args.root, args.output)
        return
    decode(read_csv(args.root / 'intel' / 'summary.csv'), args.output)
    large(args.root, args.output)
    concurrency(args.root, args.output)


if __name__ == '__main__':
    main()
