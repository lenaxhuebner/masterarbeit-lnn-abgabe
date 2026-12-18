#!/usr/bin/env python3
"""Export row-normalized WiMANS confusion matrices, without forced argmax."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from src.analysis.wimans_confusion_metrics import LABELS, PREDICTED_LABELS

DATA = ROOT / 'results/wimans/confusion_matrices'
OUT = ROOT / 'figures/wimans/confusion_matrices'
TITLES = {'pooled_lstm': 'LSTM mit Pooling · 10 Seeds', 'native_lstm': 'LSTM ohne Pooling · 10 Seeds',
          'native_cfc_partial': 'CfC ohne Pooling · Seed 39, unvollständig'}


def draw(ax, matrix, rows, columns, title):
    normalized = np.divide(matrix * 100., matrix.sum(1, keepdims=True),
                           out=np.zeros_like(matrix, dtype=float), where=matrix.sum(1, keepdims=True) > 0)
    img = ax.imshow(normalized, vmin=0, vmax=100, cmap='Blues', aspect='auto')
    ax.set_xticks(range(len(columns)), columns, rotation=45, ha='right')
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xlabel('Vorhersage (Sigmoid > 0,5)')
    ax.set_ylabel('Tatsächliches Label')
    ax.set_title(title, fontsize=11, pad=12)
    for i in range(len(rows)):
        for j in range(len(columns)):
            if matrix[i, j]:
                ax.text(j, i, f'{normalized[i,j]:.1f}', ha='center', va='center', fontsize=8,
                        color='white' if normalized[i,j] > 55 else 'black')
    return img


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    kinds = list(TITLES)
    for kind in kinds:
        counts = np.loadtxt(DATA / kind / 'confusion_counts.csv', delimiter=',', skiprows=1)
        info = json.loads((DATA / kind / 'metrics.json').read_text())
        m = info['mean']
        fig, ax = plt.subplots(figsize=(11, 7.2), layout='constrained')
        image = draw(ax, counts, LABELS, PREDICTED_LABELS, TITLES[kind] +
                     '\nAbwesenheit ausdrücklich mitbewertet')
        fig.colorbar(image, ax=ax, label='Anteil innerhalb des tatsächlichen Labels (%)', shrink=.8)
        fig.supxlabel(f"Gesamt-Accuracy: {100*m['overall_accuracy']:.2f} %   |   Aktivität bei Anwesenden korrekt: "
                      f"{100*m['present_activity_accuracy']:.2f} %\n"
                      'Ruhe = anwesend ohne Bewegung. Mehrere Aktivitäten = mehrere positive Ausgaben; kein Argmax.', fontsize=9)
        fig.savefig(OUT / (kind + '_with_absence.pdf'))
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), layout='constrained')
    for ax, kind in zip(axes, kinds):
        matrix = np.loadtxt(DATA / kind / 'presence_counts.csv', delimiter=',')
        image = draw(ax, matrix, ['Abwesend', 'Anwesend'], ['Abwesend', 'Anwesend'], TITLES[kind])
    fig.colorbar(image, ax=axes, label='Zeilenanteil (%)', shrink=.8)
    fig.suptitle('Erkennt das Modell Anwesenheit?\nAnwesend vorhergesagt = mindestens eine Aktivität über der Schwelle', fontsize=12)
    fig.savefig(OUT / 'presence_comparison.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
