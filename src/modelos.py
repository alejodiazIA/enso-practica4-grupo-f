"""Carga, evaluación cronológica y persistencia de modelos de demanda."""

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

PASO = 5
POR_DIA = 288
METODOS = {
    "Regresión armónica": (2, 4, 8, 12),
    "Perfil semanal": (2, 4, 8, 16),
}


def leer_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        dialect = csv.Sniffer().sniff(stream.read(8192), delimiters=",;\t|")
        stream.seek(0)
        reader = csv.DictReader(stream, dialect=dialect, strict=True)
        if not {"Hora", "Real"} <= set(reader.fieldnames or []):
            raise ValueError("El CSV debe contener las columnas Hora y Real.")
        rows = []
        for line, row in enumerate(reader, 2):
            try:
                if None in row or None in row.values():
                    raise ValueError("número de columnas incorrecto")
                timestamp = datetime.fromisoformat(row["Hora"].strip())
                if timestamp.tzinfo or timestamp.second or timestamp.microsecond or timestamp.minute % PASO:
                    raise ValueError("se espera una fecha local alineada a cinco minutos")
                values = [numero(row[col]) if col in row else np.nan
                          for col in ("Real", "Programada")]
                rows.append((np.datetime64(timestamp, "m"), *values))
            except ValueError as exc:
                raise ValueError(f"Fila {line}: {exc}") from exc
    if not rows:
        raise ValueError("El CSV está vacío.")
    data = np.array(rows, dtype=[("hora", "datetime64[m]"), ("real", "f8"), ("plan", "f8")])
    data.sort(order="hora")
    if np.any(np.diff(data["hora"]) == np.timedelta64(0, "m")):
        raise ValueError("El CSV contiene fechas duplicadas.")
    return data


def numero(value):
    value = value.strip()
    if value.lower() in {"", "na", "nan", "null"}:
        return np.nan
    result = float(value.replace(",", "."))
    if not np.isfinite(result):
        raise ValueError("valor numérico no finito")
    return result


def limpiar(data, mode, window=12, constant=0):
    data = data.copy()
    missing = np.flatnonzero(np.isnan(data["real"]))
    if mode == "Eliminar":
        return data[np.isfinite(data["real"])]
    if mode == "Constante":
        if not np.isfinite(constant):
            raise ValueError("La constante debe ser finita.")
        data["real"][missing] = constant
        return data
    if mode not in {"Media", "Mediana"} or window < 1:
        raise ValueError("Elige un método y una ventana positiva.")
    values = data["real"]
    original = values.copy()
    ticks = data["hora"].astype("int64")
    for pos in missing:
        start = np.searchsorted(ticks, ticks[pos] - PASO * window)
        history = original[start:pos]
        history = history[np.isfinite(history)]
        if not len(history):
            raise ValueError("Un hueco carece de datos anteriores en su ventana. Amplía la ventana o elige otro método.")
        values[pos] = np.mean(history) if mode == "Media" else np.median(history)
    return data


def indices(horas):
    tick = horas.astype("datetime64[m]").astype("int64")
    day, minute = np.divmod(tick, 1440)
    return day, minute


def rasgos(horas, harmonics):
    day, minute = indices(horas)
    daily = 2 * np.pi * minute / 1440
    annual = 2 * np.pi * day / 365.2425
    weekday = (day + 3) % 7
    columns = [np.ones(len(day)), np.sin(annual), np.cos(annual)]
    columns.extend((weekday == weekday_index).astype(float) for weekday_index in range(6))
    for k in range(1, harmonics + 1):
        for wave in (np.sin(k * daily), np.cos(k * daily)):
            columns.extend([wave, wave * (weekday >= 5), wave * np.sin(annual), wave * np.cos(annual)])
    return np.column_stack(columns)


def ajustar(train, method, param):
    if method not in METODOS or param not in METODOS[method] or len(train) < 2:
        raise ValueError("Modelo, hiperparámetro o conjunto de entrenamiento inválido.")
    model = {"version": 1, "metodo": method, "parametro": param,
             "variable": "Real", "paso_min": PASO, "fin_entrenamiento": str(train["hora"][-1])}
    if method == "Regresión armónica":
        x = rasgos(train["hora"], param)
        gram = x.T @ x
        gram.flat[::gram.shape[0] + 1] += 1
        model["pesos"] = np.linalg.solve(gram, x.T @ train["real"]).tolist()
    else:
        recent = train[train["hora"] >= train["hora"][-1] - np.timedelta64(param * 7, "D")]
        day, minute = indices(recent["hora"])
        slots = ((day + 3) % 7) * POR_DIA + minute // PASO
        counts = np.bincount(slots, minlength=POR_DIA * 7)
        totals = np.bincount(slots, weights=recent["real"], minlength=POR_DIA * 7)
        model["pesos"] = np.divide(totals, counts, out=np.full(POR_DIA * 7, recent["real"].mean()),
                                   where=counts > 0).tolist()
    return model


def predecir(model, horas):
    if model["metodo"] == "Regresión armónica":
        return rasgos(horas, model["parametro"]) @ model["pesos"]
    day, minute = indices(horas)
    return np.asarray(model["pesos"])[((day + 3) % 7) * POR_DIA + minute // PASO]


def metricas(real, forecast):
    error = real - forecast
    nonzero = real != 0
    return {"MAE": float(np.mean(np.abs(error))), "RMSE": float(np.sqrt(np.mean(error ** 2))),
            "MAPE": float(100 * np.mean(np.abs(error[nonzero] / real[nonzero]))) if nonzero.any() else None}


def separar(data, train_days, test_days):
    if min(train_days, test_days) < 1 or not len(data):
        raise ValueError("Introduce tamaños positivos y carga datos limpios.")
    end = data["hora"][-1] + np.timedelta64(PASO, "m")
    split = end - np.timedelta64(test_days, "D")
    start = split - np.timedelta64(train_days, "D")
    if start < data["hora"][0]:
        raise ValueError("El CSV no cubre las dos ventanas solicitadas.")
    train = data[(data["hora"] >= start) & (data["hora"] < split)]
    test = data[data["hora"] >= split]
    if min(len(train), len(test)) < 2:
        raise ValueError("Las ventanas no tienen observaciones suficientes.")
    return train, test


def entrenar(data, method, param, train_days, test_days):
    train, test = separar(data, train_days, test_days)
    model = ajustar(train, method, param)
    model["metricas"] = metricas(test["real"], predecir(model, test["hora"]))
    model["metricas_entrenamiento"] = metricas(train["real"], predecir(model, train["hora"]))
    return model, test, (len(train), len(test))


def optimizar(data, method, base, step, validation, test):
    if min(base, step, validation, test) < 1 or not len(data):
        raise ValueError("Introduce ventanas positivas y carga datos limpios.")
    if step < validation + test:
        raise ValueError("El incremento debe cubrir al menos la suma de validación y test.")
    timestamps = data["hora"]
    first = timestamps[0]
    end = timestamps[-1] + np.timedelta64(PASO, "m")
    days = lambda n: np.timedelta64(n, "D")
    initial = first + days(base)
    final = end - days(validation + test)
    boundaries = list(np.arange(initial, final + np.timedelta64(PASO, "m"), days(step)))
    # Evalúa también hasta el final del CSV. Sustituye la última ventana
    # periódica si sus bloques de validación y test se solaparían.
    if boundaries and boundaries[-1] < final:
        if final - boundaries[-1] < days(validation + test):
            boundaries.pop()
        boundaries.append(final)
    cuts = [timestamps.searchsorted([boundary, boundary + days(validation),
                                    boundary + days(validation + test)])
            for boundary in boundaries]
    if not cuts or any(min(a, b - a, c - b) < 2 for a, b, c in cuts):
        raise ValueError("No hay datos suficientes para las ventanas de optimización.")
    report = []
    for a, b, c in cuts:
        train, val, holdout = data[:a], data[a:b], data[b:c]
        candidates = [ajustar(train, method, p) for p in METODOS[method]]
        chosen = min(candidates, key=lambda m: metricas(val["real"], predecir(m, val["hora"]))["MAE"])
        scores = metricas(holdout["real"], predecir(chosen, holdout["hora"]))
        report.append({"filas": [len(train), len(val), len(holdout)],
                       "parametro": chosen["parametro"], "metricas": scores})
    # El modelo obtenido en la última ventana se evalúa sin reajuste con su test.
    chosen["metricas"] = report[-1]["metricas"]
    chosen["ventanas"] = report
    return chosen, holdout


def guardar(model, path):
    Path(path).write_text(json.dumps(model, ensure_ascii=False, indent=2, allow_nan=False),
                          encoding="utf-8")


def cargar(path):
    try:
        model = json.loads(Path(path).read_text(encoding="utf-8"))
        method = model["metodo"]
        param = model["parametro"]
        size = 9 + 8 * param if method == "Regresión armónica" else POR_DIA * 7
        weights = np.asarray(model["pesos"], dtype=float)
        if (model["version"] != 1 or model["variable"] != "Real" or model["paso_min"] != PASO
                or param not in METODOS[method] or weights.shape != (size,)
                or not np.isfinite(weights).all()):
            raise ValueError("esquema incompatible")
        datetime.fromisoformat(model["fin_entrenamiento"])
        for entry in model.get("ventanas", []):
            counts = entry["filas"]
            if (len(counts) != 3 or any(type(n) is not int or n < 2 for n in counts)
                    or entry["parametro"] not in METODOS[method]
                    or not np.isfinite(entry["metricas"]["MAE"]) or entry["metricas"]["MAE"] < 0):
                raise ValueError("ventana inválida")
        scores = model["metricas"]
        if not all(np.isfinite(scores[k]) and scores[k] >= 0 for k in ("MAE", "RMSE")):
            raise ValueError("métricas inválidas")
        if scores["MAPE"] is not None and (not np.isfinite(scores["MAPE"]) or scores["MAPE"] < 0):
            raise ValueError("MAPE inválido")
        return model
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError("El modelo JSON está dañado o tiene un formato incompatible.") from exc
