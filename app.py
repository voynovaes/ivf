from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any

app = FastAPI(
    title="IVF Calculator API",
    description="Предсказание вероятности успеха ЭКО на основе Random Forest",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # при продакшн-деплое замени на конкретный домен
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

# ── Загрузка модели при старте ──────────────────────────────────────────────
try:
    package = joblib.load("ivf_calculator_deploy.pkl")
except FileNotFoundError:
    raise RuntimeError("Файл ivf_calculator_deploy.pkl не найден рядом с app.py")

models         = package["models"]           # dict: target_name -> fitted RF
scaler         = package["scaler"]           # StandardScaler (обучен на всех признаках)
imputer        = package["imputer"]          # IterativeImputer
label_encoders = package["label_encoders"]   # dict: col_name -> LabelEncoder
target_labels  = package["target_labels"]    # dict: target_name -> русское название

# Порядок признаков, которые ожидает scaler/imputer
ALL_FEATURES = list(scaler.feature_names_in_)

# Признаки, используемые каждой моделью (subset ALL_FEATURES)
# Берём из пакета; ключи совпадают с target_cols
DEPLOY_FEATURES: Dict[str, list] = package.get(
    "deploy_models_features",
    {t: package["calculator_features"] for t in models}
)

# ── Схема входных данных ─────────────────────────────────────────────────────
# Поля калькулятора → имена признаков в модели
CALCULATOR_FEATURES = [
    "age",                                    # возраст (доп., не в CALCULATOR_FEATURES модели)
    "weight",                                 # вес    (доп.)
    "Height",
    "BMI",
    "AMHquantitatively(concentrationng/ml)",
    "Embryo_quality",
    "FSHinitial(mIU/ml)number",
    "LH(mIU/ml)number",
    "TSHinitial(IU/ml)number",
    "FreeT4initial(pmol/L)number",
    "Initialprolactin(mIU/L)",
    "Periovulatoryestradiol(pmol/L)number",
]

class PatientData(BaseModel):
    features: Dict[str, Any]
    # Пример:
    # {
    #   "age": 32,
    #   "weight": 65.0,
    #   "Height": 165.0,
    #   "BMI": 23.9,
    #   "AMHquantitatively(concentrationng/ml)": 2.5,
    #   "Embryo_quality": "A",
    #   "FSHinitial(mIU/ml)number": 6.5,
    #   "LH(mIU/ml)number": 5.0,
    #   "TSHinitial(IU/ml)number": 1.8,
    #   "FreeT4initial(pmol/L)number": 14.5,
    #   "Initialprolactin(mIU/L)": 280,
    #   "Periovulatoryestradiol(pmol/L)number": 3500
    # }

# ── Вспомогательная функция: encode + impute + scale ─────────────────────────
def preprocess(raw_features: Dict[str, Any]) -> pd.DataFrame:
    """
    1. Создаём строку со всеми признаками (NaN для пропущенных).
    2. Кодируем категориальные через LabelEncoder (как при обучении).
    3. Прогоняем через IterativeImputer + StandardScaler.
    Возвращает pd.DataFrame (1 строка, все признаки).
    """
    # Шаг 1: заготовка строки с NaN
    row = {feat: np.nan for feat in ALL_FEATURES}

    # Шаг 2: заполняем введёнными значениями
    for feat, val in raw_features.items():
        if feat not in row:
            continue  # игнорируем age/weight — они не в модели (если не нужны)
        # Категориальные → encode
        if feat in label_encoders:
            try:
                val = int(label_encoders[feat].transform([str(val)])[0])
            except ValueError:
                # Если значение не встречалось при обучении — ставим 0
                val = 0
        row[feat] = val

    # Шаг 3: если BMI не пришёл, но есть weight/Height — вычислим
    if np.isnan(row.get("BMI", np.nan)):
        w = raw_features.get("weight") or raw_features.get("Weight")
        h = raw_features.get("Height") or raw_features.get("height")
        if w and h and float(h) > 0:
            row["BMI"] = float(w) / (float(h) / 100) ** 2

    df = pd.DataFrame([row], columns=ALL_FEATURES)

    # Шаг 4: impute → scale
    df_imputed = pd.DataFrame(
        imputer.transform(df),
        columns=ALL_FEATURES
    )
    df_scaled = pd.DataFrame(
        scaler.transform(df_imputed),
        columns=ALL_FEATURES
    )
    return df_scaled


# ── Эндпоинты ────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """Проверка работоспособности сервера."""
    return {"status": "ok", "models_loaded": list(models.keys())}


@app.get("/features")
def get_features():
    """Мета-информация о признаках для построения формы на фронтенде."""
    return {
        "calculator_features": CALCULATOR_FEATURES,
        "feature_meta": package.get("feature_meta", {}),
        "target_labels": target_labels,
    }


@app.post("/predict")
def predict(patient: PatientData):
    """
    Принимает данные пациентки, возвращает вероятности трёх исходов ЭКО.

    Ответ:
    {
      "status": "ok",
      "probabilities": {
        "Имплантация (Outcome)": 72.3,
        "Беременность на 12 неделях": 61.1,
        "Беременность >22 недель": 54.8
      }
    }
    """
    try:
        df_scaled = preprocess(patient.features)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Ошибка предобработки данных: {e}")

    predictions = {}
    for target_name, model in models.items():
        # Берём только те признаки, на которых обучена конкретная модель
        feats = DEPLOY_FEATURES.get(target_name, CALCULATOR_FEATURES)
        # Оставляем только те, что есть в df_scaled
        feats_available = [f for f in feats if f in df_scaled.columns]

        try:
            X_input = df_scaled[feats_available]
            proba = model.predict_proba(X_input)[0]
            # predict_proba возвращает [P(0), P(1)] — берём вероятность класса 1
            prob_positive = float(proba[1]) if len(proba) > 1 else float(proba[0])
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Ошибка модели ({target_name}): {e}")

        label = target_labels.get(target_name, target_name)
        predictions[label] = round(prob_positive * 100, 1)

    return {"status": "ok", "probabilities": predictions}


# ── Локальный запуск ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    # Запуск: python app.py
    # или:    uvicorn app:app --reload --port 8000
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
