import tempfile
import unittest
from pathlib import Path

import numpy as np

from src import modelos as ml


class ModelosTest(unittest.TestCase):
    def setUp(self):
        time = np.datetime64("2025-01-01T00:00") + np.arange(60 * 288) * np.timedelta64(5, "m")
        data = np.zeros(len(time), dtype=[("hora", "datetime64[m]"), ("real", "f8"), ("plan", "f8")])
        data["hora"] = time
        data["real"] = 20_000 + 2_000 * np.sin(np.arange(len(time)) * 2 * np.pi / 288)
        self.data = data

    def test_importa_separador_y_detecta_vacios(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "entrada.csv"
            path.write_text('Hora;Real;Programada\n2025-01-01 00:00;"101,5";95\n2025-01-01 00:05;;96\n')
            raw = ml.leer_csv(path)
        self.assertTrue(np.isnan(raw["real"][1]))
        self.assertEqual(ml.limpiar(raw, "Mediana")["real"][1], 101.5)

    def test_test_no_entra_en_ajuste(self):
        modified = self.data.copy()
        modified["real"][-7 * 288:] *= 10
        for method in ml.METODOS:
            before, _, _ = ml.entrenar(self.data, method, 4, 30, 7)
            after, _, _ = ml.entrenar(modified, method, 4, 30, 7)
            self.assertEqual(before["pesos"], after["pesos"])
            self.assertNotEqual(before["metricas"], after["metricas"])

    def test_optimizacion_selecciona_sin_test_y_modelo_round_trip(self):
        modified = self.data.copy()
        modified["real"][-5 * 288:] *= 10
        for method in ml.METODOS:
            model, test = ml.optimizar(self.data, method, 30, 10, 5, 5)
            after, _ = ml.optimizar(modified, method, 30, 10, 5, 5)
            self.assertEqual(model["pesos"], after["pesos"])
            self.assertEqual(model["parametro"], after["parametro"])
            self.assertEqual(len(model["ventanas"]), 3)
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "modelo.json"
                ml.guardar(model, path)
                np.testing.assert_array_equal(ml.predecir(model, test["hora"]),
                                              ml.predecir(ml.cargar(path), test["hora"]))
                path.write_text('{"version": 1}')
                with self.assertRaises(ValueError):
                    ml.cargar(path)

    def test_ultima_ventana_llega_al_fin_del_csv(self):
        data = self.data[:-3 * 288]
        optimized, holdout = ml.optimizar(data, "Perfil semanal", 30, 10, 5, 5)
        self.assertEqual(len(optimized["ventanas"]), 2)
        self.assertEqual(holdout["hora"][-1], data["hora"][-1])

    def test_rechaza_ventanas_invalidas(self):
        with self.assertRaises(ValueError):
            ml.separar(self.data, 365, 30)
        with self.assertRaises(ValueError):
            ml.optimizar(self.data, "Perfil semanal", 30, 1, 5, 5)


if __name__ == "__main__":
    unittest.main()
