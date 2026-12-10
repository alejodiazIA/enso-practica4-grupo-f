"""Interfaz gráfica del subsistema de previsión de demanda."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

from . import modelos as ml

BASE = Path(__file__).resolve().parents[2]


class Aplicacion(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Previsión de demanda eléctrica · Grupo F")
        self.geometry("1140x760")
        self.minsize(890, 650)
        self.raw = self.clean = self.test = None
        self.models = {}
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.buttons = []
        self.pending = False
        self.configure(background="#edf1f5")

        self.panel = ttk.Frame(self, padding=16)
        self.panel.pack(fill="both", expand=True)
        ttk.Label(self.panel, text="Previsión de demanda eléctrica",
                  font=("TkDefaultFont", 23, "bold")).pack(anchor="w", pady=(0, 8))
        sources = ttk.LabelFrame(self.panel, text="Datos y preprocesado", padding=8)
        sources.pack(fill="x", pady=4)
        self.button(sources, "Abrir CSV…", self.open_csv)
        self.preprocessing = self.select(sources, "Valores ausentes", ("Eliminar", "Media", "Mediana", "Constante"))
        self.lookback = self.entry(sources, "Ventana (pasos)", 12)
        self.constant = self.entry(sources, "Constante", 0)
        self.clean_button = self.button(sources, "Preprocesar", self.preprocess, lambda: self.raw is not None)

        training = ttk.LabelFrame(self.panel, text="Entrenamiento y modelos", padding=8)
        training.pack(fill="x", pady=4)
        self.method = self.select(training, "Método", tuple(ml.METODOS))
        self.parameter = self.entry(training, "Hiperparámetro", 4)
        self.train_days = self.entry(training, "Entreno (días)", 365)
        self.test_days = self.entry(training, "Test (días)", 30)
        self.button(training, "Entrenar", self.train, self.has_clean)
        self.button(training, "Cargar JSON…", self.load_model)
        self.button(training, "Guardar JSON…", self.save_model, self.has_model)

        optimization = ttk.LabelFrame(self.panel, text="Optimización con ventanas incrementales", padding=8)
        optimization.pack(fill="x", pady=4)
        self.start_days = self.entry(optimization, "Entreno inicial (días)", 365)
        self.step_days = self.entry(optimization, "Incremento (días)", 30)
        self.validation_days = self.entry(optimization, "Validación (días)", 7)
        self.optimize_test_days = self.entry(optimization, "Test (días)", 7)
        self.button(optimization, "Optimizar con CSV actual", self.optimize, self.has_model)

        self.status = tk.StringVar(value="Abre un CSV con las columnas Hora y Real, o carga un modelo JSON.")
        ttk.Label(self.panel, textvariable=self.status, wraplength=850).pack(anchor="w", pady=6)
        self.tabs = ttk.Notebook(self.panel)
        self.tabs.pack(fill="both", expand=True)
        self.data_tab = ttk.Frame(self.tabs, padding=8)
        self.model_tab = ttk.Frame(self.tabs, padding=8)
        self.graph_tab = ttk.Frame(self.tabs, padding=8)
        self.tabs.add(self.data_tab, text="Vista previa del CSV")
        self.tabs.add(self.model_tab, text="Ficha del modelo")
        self.tabs.add(self.graph_tab, text="Curvas de demanda")
        self.preview = ttk.Treeview(self.data_tab, columns=("hora", "real", "plan"), show="headings", height=12)
        for col, title in zip(("hora", "real", "plan"), ("Hora", "Real (MW)", "Programada (MW)")):
            self.preview.heading(col, text=title)
        self.preview.pack(fill="both", expand=True)
        self.info = tk.Text(self.model_tab, wrap="word", state="disabled", height=10)
        scrollbar = ttk.Scrollbar(self.model_tab, command=self.info.yview)
        scrollbar.pack(side="right", fill="y")
        self.info.configure(yscrollcommand=scrollbar.set)
        self.info.pack(side="left", fill="both", expand=True)

        graph_controls = ttk.Frame(self.graph_tab)
        graph_controls.pack(fill="x")
        ttk.Label(graph_controls, text="Modelo activo").pack(side="left", padx=4)
        self.selection = ttk.Combobox(graph_controls, state="readonly", width=27)
        self.selection.pack(side="left", padx=4)
        self.selection.bind("<<ComboboxSelected>>", lambda _: self.refresh())
        self.interval = self.select(graph_controls, "Granularidad", ("5 min", "1 hora", "1 día"))
        self.interval.bind("<<ComboboxSelected>>", lambda _: self.draw())
        self.window = self.select(graph_controls, "Ventana", ("Test del modelo", "CSV completo", "Últimos 7 días"))
        self.window.bind("<<ComboboxSelected>>", lambda _: self.draw())
        self.curves = ttk.Notebook(self.graph_tab)
        self.curves.pack(fill="both", expand=True, pady=5)
        self.charts = {}
        for label in ("Superpuestas", "Real", "Programada", "Prevista"):
            canvas = tk.Canvas(self.curves, bg="#ffffff", highlightthickness=0)
            self.curves.add(canvas, text=label)
            canvas.bind("<Configure>", lambda _, name=label: self.draw(name))
            self.charts[label] = canvas
        self.enable()

    def button(self, parent, label, action, enabled=lambda: True):
        button = ttk.Button(parent, text=label, command=lambda: self.attempt(action))
        button.pack(side="left", padx=4)
        self.buttons.append((button, enabled))
        return button

    @staticmethod
    def field(parent, label):
        frame = ttk.Frame(parent)
        frame.pack(side="left", padx=5)
        ttk.Label(frame, text=label).pack(anchor="w")
        return frame

    def entry(self, parent, label, value):
        control = ttk.Entry(self.field(parent, label), width=10)
        control.insert(0, str(value))
        control.pack()
        return control

    def select(self, parent, label, values):
        control = ttk.Combobox(self.field(parent, label), values=values, state="readonly",
                               width=max(len(v) for v in values))
        control.current(0)
        control.pack()
        return control

    def attempt(self, action):
        try:
            action()
        except (ValueError, OSError, csv.Error, np.linalg.LinAlgError) as exc:
            self.status.set(str(exc))
            messagebox.showerror("No se pudo completar", str(exc), parent=self)

    def has_clean(self):
        return self.clean is not None

    def has_model(self):
        return bool(self.models)

    def enable(self):
        for button, enabled in self.buttons:
            button.configure(state="normal" if not self.pending and enabled() else "disabled")

    def background(self, task, done, status):
        self.pending = True
        self.enable()
        self.status.set(status)
        future = self.pool.submit(task)

        def poll():
            if not future.done():
                self.after(80, poll)
                return
            self.pending = False
            self.attempt(lambda: done(future.result()))
            self.enable()

        self.after(80, poll)

    def open_csv(self, path=None):
        path = path or filedialog.askopenfilename(initialdir=BASE, filetypes=[("Datos CSV", "*.csv")])
        if path:
            self.background(lambda: ml.leer_csv(path), lambda rows: self.show_csv(rows, path),
                            "Leyendo el archivo CSV…")

    def show_csv(self, rows, path):
        self.raw, self.clean = rows, None
        self.preview.delete(*self.preview.get_children())
        for row in rows[:30]:
            values = [str(row["hora"]).replace("T", " ")]
            values.extend(f"{row[col]:,.1f}" if np.isfinite(row[col]) else "—" for col in ("real", "plan"))
            self.preview.insert("", "end", values=values)
        self.status.set(f"{Path(path).name} · {len(rows):,} filas · {np.isnan(rows['real']).sum():,} valores ausentes en Real.")
        self.tabs.select(self.data_tab)
        self.draw()

    def preprocess(self):
        mode = self.preprocessing.get()
        window = int(self.lookback.get()) if mode in {"Media", "Mediana"} else 12
        constant = float(self.constant.get()) if mode == "Constante" else 0
        count = np.isnan(self.raw["real"]).sum()
        if count and not messagebox.askyesno("Confirmar preprocesado", f"¿Aplicar {mode} a {count} ausencias?", parent=self):
            return
        self.clean = ml.limpiar(self.raw, mode, window, constant)
        if not len(self.clean):
            self.clean = None
            raise ValueError("El preprocesado no ha conservado ninguna observación.")
        self.status.set(f"Preprocesado completado. {len(self.clean):,} filas disponibles.")
        self.enable()

    def train(self):
        method, param = self.method.get(), int(self.parameter.get())
        train_days, test_days = int(self.train_days.get()), int(self.test_days.get())

        def finish(result):
            model, holdout, counts = result
            self.install(model, holdout, "Entrenado")
            self.status.set(f"Separación completada: {counts[0]:,} filas de entrenamiento y {counts[1]:,} de test.")

        self.background(lambda: ml.entrenar(self.clean, method, param, train_days, test_days),
                        finish, "Entrenando y evaluando en una ventana posterior…")

    def optimize(self):
        if not self.has_clean():
            raise ValueError("Abre y preprocesa el CSV actualizado antes de optimizar.")
        active, _ = self.active()
        method = active["metodo"]
        windows = [int(field.get()) for field in (self.start_days, self.step_days, self.validation_days, self.optimize_test_days)]

        def finish(result):
            model, holdout = result
            self.install(model, holdout, "Optimizado")
            self.status.set(f"Optimización completada con {len(model['ventanas'])} ventanas incrementales.")

        self.background(lambda: ml.optimizar(self.clean, method, *windows), finish,
                        "Comparando hiperparámetros en ventanas de validación…")

    def install(self, model, holdout, kind):
        label = f"{model['metodo']} · {kind}"
        self.models[label] = (model, holdout)
        self.selection.configure(values=tuple(self.models))
        self.selection.set(label)
        self.tabs.select(self.model_tab)
        self.refresh()

    def active(self):
        return self.models.get(self.selection.get(), (None, None))

    def load_model(self):
        path = filedialog.askopenfilename(initialdir=BASE, filetypes=[("Modelo JSON", "*.json")])
        if path:
            self.install(ml.cargar(path), None, Path(path).stem)
            self.status.set("Modelo recuperado correctamente.")
            self.enable()

    def save_model(self):
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("Modelo JSON", "*.json")])
        if path:
            ml.guardar(self.active()[0], path)
            self.status.set(f"Modelo guardado en {Path(path).name}.")

    def refresh(self):
        model, _ = self.active()
        if model is not None:
            method = model["metodo"]
            parameter_name = "Armónicos diarios" if method == "Regresión armónica" else "Semanas de histórico"
            scores = model["metricas"]
            mape = "no definido" if scores["MAPE"] is None else f"{scores['MAPE']:.2f} %"
            lines = [method, f"Variable: {model['variable']} (MW)   ·   Paso: {model['paso_min']} min",
                     f"{parameter_name}: {model['parametro']}   ·   Fin del ajuste: {model['fin_entrenamiento']}",
                     "", "Métricas de test", f"MAE: {scores['MAE']:.2f} MW    RMSE: {scores['RMSE']:.2f} MW    MAPE: {mape}"]
            for i, win in enumerate(model.get("ventanas", []), 1):
                a, b, c = win["filas"]
                lines.append(f"Ventana {i}: entreno {a:,}, validación {b:,}, test {c:,} · parámetro {win['parametro']} · MAE {win['metricas']['MAE']:.2f} MW")
            self.info.configure(state="normal")
            self.info.delete("1.0", "end")
            self.info.insert("end", "\n".join(lines))
            self.info.configure(state="disabled")
        self.draw()

    def draw(self, only=None):
        model, test = self.active()
        window = self.window.get()
        data = test if window == "Test del modelo" and test is not None else self.raw
        for label, canvas in self.charts.items():
            if only is not None and label != only:
                continue
            canvas.delete("all")
            width, height = canvas.winfo_width(), canvas.winfo_height()
            if width < 100 or height < 100:
                continue
            if data is None or not len(data):
                canvas.create_text(24, 24, text="Abre un CSV para visualizar las curvas.", anchor="nw")
                continue
            subset = data[data["hora"] >= data["hora"][-1] - np.timedelta64(7, "D")] if window == "Últimos 7 días" else data
            self.plot(canvas, width, height, label, model, subset)

    def plot(self, canvas, width, height, label, model, data):
        minutes = {"5 min": 5, "1 hora": 60, "1 día": 1440}[self.interval.get()]
        ticks = data["hora"].astype("int64")
        # Conserva puntos extremos al reducir los datos al ancho disponible.
        buckets, inverse = np.unique(ticks // minutes * minutes, return_inverse=True)
        series = {"Real": data["real"], "Programada": data["plan"]}
        if model is not None:
            series["Prevista"] = ml.predecir(model, data["hora"])
        rendered = {}
        for name, values in series.items():
            if label != "Superpuestas" and label != name:
                continue
            valid = np.isfinite(values)
            totals = np.bincount(inverse[valid], weights=values[valid], minlength=len(buckets))
            counts = np.bincount(inverse[valid], minlength=len(buckets))
            y = np.divide(totals, counts, out=np.full(len(buckets), np.nan), where=counts > 0)
            if np.isfinite(y).any():
                rendered[name] = y
        if not rendered:
            canvas.create_text(24, 24, text="No hay datos para esta curva.", anchor="nw")
            return
        low = min(np.nanmin(y) for y in rendered.values())
        high = max(np.nanmax(y) for y in rendered.values())
        left, right, top, bottom = 75, width - 18, 38, height - 33
        span = max(high - low, 1)
        duration = max(buckets[-1] - buckets[0], 1)
        colors = {"Real": "#165fbd", "Programada": "#ac580b", "Prevista": "#007d64"}
        for k in range(5):
            ypos = bottom - (bottom - top) * k / 4
            canvas.create_line(left, ypos, right, ypos, fill="#dbe4ed")
            canvas.create_text(left - 8, ypos, text=f"{low + span * k / 4:,.0f}", anchor="e", fill="#34465a")
        canvas.create_text(18, 13, text="MW", anchor="nw", fill="#34465a")
        for pos, (name, y) in enumerate(rendered.items()):
            color = colors[name]
            canvas.create_text(left + pos * 115, 15, text=name, fill=color, anchor="w")
            stride = max(1, len(y) // (right - left))
            points = []
            for start in range(0, len(y), stride):
                valid = np.flatnonzero(np.isfinite(y[start:start + stride])) + start
                if len(valid):
                    points.extend(sorted({valid[np.argmin(y[valid])], valid[np.argmax(y[valid])]}))
            segments = np.split(np.asarray(points, dtype=int), np.flatnonzero(np.diff(points) > stride * 2) + 1)
            for segment in segments:
                coords = [(left + (right-left)*(buckets[i]-buckets[0])/duration,
                           bottom - (bottom-top)*(y[i]-low)/span) for i in segment]
                if len(coords) >= 2:
                    canvas.create_line(*coords, fill=color, width=1.5)
                elif coords:
                    x, cy = coords[0]
                    canvas.create_oval(x-2, cy-2, x+2, cy+2, fill=color, outline=color)
        for i in range(4):
            time = int(buckets[0] + duration * i / 3)
            text = str(np.datetime64(time, "m")).replace("T", " ")
            canvas.create_text(left + (right-left)*i/3, bottom+10, text=text,
                               anchor=("nw" if i == 0 else "ne" if i == 3 else "n"), fill="#34465a")


def consola(path):
    data = ml.leer_csv(path)
    print(f"{len(data)} filas. Primeras observaciones:\n{data[:5]}")
    while True:
        try:
            print(f"Ausencias en Real: {np.isnan(data['real']).sum()}")
            mode = input("Eliminar, Media, Mediana o Constante: ").strip().capitalize()
            window = int(input("Ventana de 5 min: ")) if mode in {"Media", "Mediana"} else 12
            constant = float(input("Constante: ")) if mode == "Constante" else 0
            if input("¿Aplicar? [s/N] ").lower() != "s":
                return
            clean = ml.limpiar(data, mode, window, constant)
            print(f"Preprocesado completado: {len(clean)} filas.")
            train, test = int(input("Días de entrenamiento: ")), int(input("Días de test: "))
            for method in ml.METODOS:
                model, _, counts = ml.entrenar(clean, method, 4, train, test)
                print(f"{method} · {counts} filas · entreno {model['metricas_entrenamiento']} · test {model['metricas']}")
            return
        except ValueError as exc:
            print(f"Error: {exc}. Prueba otra configuración.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Abrir el CSV indicado")
    parser.add_argument("--consola", type=Path, help="Entrenar los dos métodos desde una consola")
    parser.add_argument("--modelo", type=Path, help="Abrir un modelo y mostrar su ficha")
    args = parser.parse_args()
    if args.consola:
        try:
            consola(args.consola)
        except (OSError, ValueError, csv.Error) as exc:
            parser.exit(1, f"Error: {exc}\n")
        return
    if args.modelo:
        try:
            print(ml.cargar(args.modelo))
        except (OSError, ValueError) as exc:
            parser.exit(1, f"Error: {exc}\n")
        return
    app = Aplicacion()
    if args.csv:
        app.open_csv(args.csv)
    app.mainloop()


if __name__ == "__main__":
    main()
