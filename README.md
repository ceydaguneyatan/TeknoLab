# TeknoLAB — Introduction to Machine Learning

## Ödevler

| # | İçerik | Dosya |
|---|---|---|
| Ödev 1 | Sunumda kırmızı işaretli konular (Confusion Matrix, Precision & Recall, F1 Score, ROC-AUC, Regularization) | — |
| Ödev 2 | StatQuest video kaynakları | — |
| Ödev 3 | Programlama ödevi: Taming the Imbalanced Dataset | `homework1.ipynb` |

---

## Ödev 3 — Taming the Imbalanced Dataset

**Dataset:** German Credit Risk (`german_credit.csv`) — `0 = Safe`, `1 = Risk`  
**Amaç:** Dengesiz veri setinde `LogisticRegression` kullanarak **Risk (class 1)** sınıfı için **Recall** ve **F1-score** değerlerini iyileştirmek.

### Kullanılan Yöntemler ve Test Seti Sonuçları

- Ön işleme (`StandardScaler` + `OneHotEncoder`) sadece eğitim verisi üzerinde `Pipeline` / `ImbPipeline` ile uygulandı.
- Eşik seçimi (*Threshold moving*), test setine dokunulmadan eğitim verisi içinde **5-Fold Stratified Cross-Validation** ile belirlendi.
- Kategorik sütunlar nedeniyle SMOTE adımında kategorik-duyarlı **`SMOTENC`** tercih edildi.

| Technique | Accuracy | Precision (class 1) | Recall (class 1) | F1-score (class 1) |
|---|---|---|---|---|
| Baseline: logistic regression | 0.7350 | 0.6000 | 0.3500 | 0.4421 |
| **Class weights (`balanced`)** | **0.7500** | 0.5714 | **0.6667** | **0.6154** |
| Threshold moving (`thr=0.3`) | 0.7350 | 0.5507 | 0.6333 | 0.5891 |
| Random oversampling | 0.7400 | 0.5588 | 0.6333 | 0.5938 |
| SMOTE (`SMOTENC`, optional) | 0.7350 | 0.5814 | 0.4167 | 0.4854 |

### Çalıştırmak İçin

```bash
pip install scikit-learn imbalanced-learn pandas numpy
jupyter notebook homework1.ipynb
