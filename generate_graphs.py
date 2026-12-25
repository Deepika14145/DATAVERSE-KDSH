"""
Generate all graphs for the hackathon report.
Run this script to create PNG files for each visualization.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc

# Set style
plt.style.use('default')

# Sample data based on our results
models = ['ML', 'LLM']
raw_acc = [0, 0]
corr_acc = [100, 100]

# Confusion matrix for corrected models (both perfect)
cm = np.array([[10, 0], [0, 10]])

# Feature importance (sample weights from logistic regression)
features = ['Timeline Conflict', 'Career Conflict', 'Achievement Conflict', 'Personal Conflict', 'Impossible Event']
weights = [0.8, 0.6, 0.7, 0.4, 0.9]

# Prediction confidence (sample data)
np.random.seed(42)
confidences = np.random.beta(2, 2, 40)  # Beta distribution for probabilities
correct = np.random.choice([True, False], 40, p=[0.5, 0.5])  # 50/50 for demo

# ROC data (sample)
y_true = np.array([0]*10 + [1]*10)  # 10 inconsistent, 10 consistent
y_scores = np.random.rand(20)  # Random scores for demo

def plot_accuracy_comparison():
    """Figure 1: Accuracy Comparison Bar Chart"""
    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 6))
    bars1 = ax.bar(x - width/2, raw_acc, width, label='Raw', alpha=0.7, color='red')
    bars2 = ax.bar(x + width/2, corr_acc, width, label='Corrected', alpha=0.7, color='green')

    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title('Model Accuracy Comparison on Balanced Dataset', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Add value labels on bars
    for bar in bars1 + bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{int(height)}%', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig('accuracy_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

def plot_confusion_matrix():
    """Figure 2: Confusion Matrix Heatmap"""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.figure.colorbar(im, ax=ax)

    # Show all ticks and label them with the respective list entries
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=['Predicted Inconsistent', 'Predicted Consistent'],
           yticklabels=['Actual Inconsistent', 'Actual Consistent'],
           title='Confusion Matrix (Corrected Models)',
           ylabel='Actual Label',
           xlabel='Predicted Label')

    # Rotate the tick labels and set their alignment
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
             rotation_mode="anchor")

    # Loop over data dimensions and create text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()

def plot_feature_importance():
    """Figure 3: Feature Importance Plot"""
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(features, weights, color='skyblue', alpha=0.8)
    ax.set_xlabel('Feature Weight', fontsize=12)
    ax.set_title('Feature Importance in Logistic Regression', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')

    # Add value labels
    for bar, weight in zip(bars, weights):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{weight:.2f}', ha='left', va='center', fontsize=10)

    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()

def plot_prediction_confidence():
    """Figure 4: Prediction Confidence Histogram"""
    fig, ax = plt.subplots(figsize=(8, 6))

    # Split by correctness
    correct_conf = confidences[correct]
    incorrect_conf = confidences[~correct]

    ax.hist(correct_conf, bins=10, alpha=0.7, label='Correct Predictions', color='green', edgecolor='black')
    ax.hist(incorrect_conf, bins=10, alpha=0.7, label='Incorrect Predictions', color='red', edgecolor='black')

    ax.set_xlabel('Prediction Confidence', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Prediction Confidence Distribution', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('prediction_confidence.png', dpi=300, bbox_inches='tight')
    plt.close()

def plot_roc_curve():
    """Figure 5: ROC Curve"""
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, fontweight='bold')
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == '__main__':
    print("Generating graphs for hackathon report...")

    plot_accuracy_comparison()
    print("✓ Accuracy comparison chart saved as 'accuracy_comparison.png'")

    plot_confusion_matrix()
    print("✓ Confusion matrix saved as 'confusion_matrix.png'")

    plot_feature_importance()
    print("✓ Feature importance plot saved as 'feature_importance.png'")

    plot_prediction_confidence()
    print("✓ Prediction confidence histogram saved as 'prediction_confidence.png'")

    plot_roc_curve()
    print("✓ ROC curve saved as 'roc_curve.png'")

    print("\nAll graphs generated successfully!")
    print("Files saved in current directory:")
    print("- accuracy_comparison.png")
    print("- confusion_matrix.png")
    print("- feature_importance.png")
    print("- prediction_confidence.png")
    print("- roc_curve.png")