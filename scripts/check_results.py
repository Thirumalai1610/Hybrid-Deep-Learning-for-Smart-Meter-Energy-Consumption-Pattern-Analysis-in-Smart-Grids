import joblib, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

cache = joblib.load(config.DEMO_CACHED_DATA)
m = cache["metrics"]
labels = cache["labels"]

print("=== REAL SGCC RESULTS ===")
print(f"Test consumers : {len(labels)}")
print(f"Theft rate     : {labels.mean()*100:.1f}%")
print(f"Days used      : {cache['n_days']}")
print()
print(f"Accuracy  : {m['accuracy']*100:.2f}%")
print(f"Precision : {m['precision']*100:.2f}%")
print(f"Recall    : {m['recall']*100:.2f}%")
print(f"F1 Score  : {m['f1']*100:.2f}%")
print(f"ROC-AUC   : {m['roc_auc']:.4f}")
