"""Reproduce la demostración del incremento con los dos CSV de la práctica."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src import modelos as ml


def describir(data, path):
    return f"{path.name}: {len(data):,} filas, {data['hora'][0]} a {data['hora'][-1]}"


def mostrar(model, prefix):
    scores = model["metricas"]
    print(f"{prefix} {model['metodo']} (parámetro {model['parametro']}): "
          f"MAE {scores['MAE']:.2f} MW, RMSE {scores['RMSE']:.2f} MW, "
          f"MAPE {scores['MAPE']:.2f} %")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prevision", type=Path)
    parser.add_argument("optimizacion", type=Path)
    args = parser.parse_args()
    prevision = ml.limpiar(ml.leer_csv(args.prevision), "Eliminar")
    actualizada = ml.limpiar(ml.leer_csv(args.optimizacion), "Eliminar")
    print(describir(prevision, args.prevision))
    print(describir(actualizada, args.optimizacion))

    for method in ml.METODOS:
        model, test, counts = ml.entrenar(prevision, method, 4, 365, 30)
        mostrar(model, "Entrenamiento inicial.")
        print(f"  Entreno {counts[0]:,} filas, test {counts[1]:,} filas de "
              f"{test['hora'][0]} a {test['hora'][-1]}.")
        optimized, holdout = ml.optimizar(actualizada, method, 365, 30, 7, 7)
        mostrar(optimized, "Modelo optimizado.")
        print(f"  {len(optimized['ventanas'])} ventanas. Último test de "
              f"{holdout['hora'][0]} a {holdout['hora'][-1]}.")
        with TemporaryDirectory() as temp_dir:
            json_path = Path(temp_dir) / "modelo.json"
            ml.guardar(optimized, json_path)
            restored = ml.cargar(json_path)
            np.testing.assert_array_equal(ml.predecir(optimized, holdout["hora"]),
                                          ml.predecir(restored, holdout["hora"]))
        print("  Predicción idéntica tras guardar y cargar el JSON.")


if __name__ == "__main__":
    main()
