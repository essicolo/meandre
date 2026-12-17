"""Configurations neuralhydrology du banc des architectures, une par variante, dans `configs/`.

Toutes partagent les données (`nh-data`, format générique), les périodes (entraînement 2001-2018 sur les stations hors du pli écarté, évaluation 2019-2021 sur toutes les stations), la perte NSE, 5 époques et la séquence de 365 jours. Seuls l'architecture, sa taille et la graine changent. MC-LSTM et le modèle hybride sortent des mm/j : leur entrée de masse et la cible ne sont pas normalisées (`mclstm.py`, neuralhydrology 1.13).

    python make_configs.py /workspace/nh-data /workspace/runs configs/
"""
import sys
from pathlib import Path

DYNAMIC = ["precipitation_mm", "tmin_c", "tmax_c", "radiation", "wind", "vapour_pressure"]
STATIC = ["mean_slope_pct", "mean_elevation_m", "f_forest", "f_agriculture", "f_urban", "f_wetland", "f_water", "f_sand", "f_silt", "f_clay", "lake_fraction", "log_area_km2", "lon", "lat", "mean_precipitation_mm", "mean_temperature_c", "snow_share"]
RAW = {"centering": "None", "scaling": "None"}

VARIANTS = {
    "cudalstm-256": dict(model="cudalstm", hidden_size=256, initial_forget_bias=3),
    "cudalstm-128": dict(model="cudalstm", hidden_size=128, initial_forget_bias=3),
    "cudalstm-64": dict(model="cudalstm", hidden_size=64, initial_forget_bias=3),
    "gru-256": dict(model="gru", hidden_size=256),
    "gru-128": dict(model="gru", hidden_size=128),
    "gru-64": dict(model="gru", hidden_size=64),
    "ealstm-256": dict(model="ealstm", hidden_size=256, initial_forget_bias=3),
    "ealstm-128": dict(model="ealstm", hidden_size=128, initial_forget_bias=3),
    "mclstm-64": dict(model="mclstm", hidden_size=64, initial_forget_bias=0, mass_inputs=["precipitation_mm"], dynamic_inputs=DYNAMIC[1:], custom_normalization={"precipitation_mm": RAW, "qobs_mm": RAW}, head="regression"),
    "mclstm-128": dict(model="mclstm", hidden_size=128, initial_forget_bias=0, mass_inputs=["precipitation_mm"], dynamic_inputs=DYNAMIC[1:], custom_normalization={"precipitation_mm": RAW, "qobs_mm": RAW}, head="regression"),
    "hybride-shm-128": dict(model="hybrid_model", conceptual_model="shm", hidden_size=128, batch_size=1024, initial_forget_bias=3, warmup_period=365, seq_length=730, dynamic_inputs=DYNAMIC + ["pet_mm"], dynamic_conceptual_inputs=["precipitation_mm_raw", "pet_mm_raw", "tmin_c_raw", "tmax_c_raw"], custom_normalization={k: RAW for k in ("precipitation_mm_raw", "pet_mm_raw", "tmin_c_raw", "tmax_c_raw", "qobs_mm")}),
    "transformer-1": dict(model="transformer", hidden_size=23, transformer_nlayers=2, transformer_nheads=1, transformer_dim_feedforward=128, transformer_dropout=0.1, transformer_positional_encoding_type="sum", transformer_positional_dropout=0.0),
    "cudalstm-256-mse": dict(model="cudalstm", hidden_size=256, initial_forget_bias=3, loss="MSE"),
    "gru-256-graine2": dict(model="gru", hidden_size=256, seed=2),
    "mclstm-64-graine2": dict(model="mclstm", hidden_size=64, initial_forget_bias=0, mass_inputs=["precipitation_mm"], dynamic_inputs=DYNAMIC[1:], custom_normalization={"precipitation_mm": RAW, "qobs_mm": RAW}, head="regression", seed=2),
    # Deuxième vague (9 décembre, 16 h 30) : modèles à stocks de taille différente et dispersion entre graines des meilleurs réseaux. Hybrides par lots de 1024 séquences (2048 dépasse la mémoire à deux sur la carte) : la boucle pas à pas du modèle conceptuel coûte par lot, 83 min par époque à 256.
    "mclstm-32": dict(model="mclstm", hidden_size=32, initial_forget_bias=0, mass_inputs=["precipitation_mm"], dynamic_inputs=DYNAMIC[1:], custom_normalization={"precipitation_mm": RAW, "qobs_mm": RAW}, head="regression"),
    "hybride-shm-64": dict(model="hybrid_model", hidden_size=64, batch_size=1024, conceptual_model="shm", initial_forget_bias=3, warmup_period=365, seq_length=730, dynamic_inputs=DYNAMIC + ["pet_mm"], dynamic_conceptual_inputs=["precipitation_mm_raw", "pet_mm_raw", "tmin_c_raw", "tmax_c_raw"], custom_normalization={k: RAW for k in ("precipitation_mm_raw", "pet_mm_raw", "tmin_c_raw", "tmax_c_raw", "qobs_mm")}),
    "hybride-shm-256": dict(model="hybrid_model", hidden_size=256, batch_size=1024, conceptual_model="shm", initial_forget_bias=3, warmup_period=365, seq_length=730, dynamic_inputs=DYNAMIC + ["pet_mm"], dynamic_conceptual_inputs=["precipitation_mm_raw", "pet_mm_raw", "tmin_c_raw", "tmax_c_raw"], custom_normalization={k: RAW for k in ("precipitation_mm_raw", "pet_mm_raw", "tmin_c_raw", "tmax_c_raw", "qobs_mm")}),
    "cudalstm-256-graine2": dict(model="cudalstm", hidden_size=256, initial_forget_bias=3, seed=2),
    "cudalstm-256-graine3": dict(model="cudalstm", hidden_size=256, initial_forget_bias=3, seed=3),
    "gru-256-graine3": dict(model="gru", hidden_size=256, seed=3),
    # Sortie positive (softplus) : une sortie linéaire peut tomber à zéro ou sous zéro à l'étiage, ce que le terme d'étiage d'été de la perte punit en logarithme (jusqu'à 4,5 % des jours simulés des GRU).
    "cudalstm-256-positif": dict(model="cudalstm", hidden_size=256, initial_forget_bias=3, output_activation="softplus"),
    "gru-256-positif": dict(model="gru", hidden_size=256, output_activation="softplus"),
}


def yaml_value(v):
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return f"'{v}'" if any(c in v for c in ":/ ") or v in ("None",) else v
    if isinstance(v, list):
        return "[" + ", ".join(yaml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {yaml_value(x)}" for k, x in v.items()) + "}"
    raise TypeError(v)


def main(data_dir, run_dir, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, variant in VARIANTS.items():
        cfg = dict(experiment_name=name, run_dir=run_dir, train_basin_file=f"{data_dir}/train.txt", validation_basin_file=f"{data_dir}/train.txt", test_basin_file=f"{data_dir}/all.txt", train_start_date="01/01/2001", train_end_date="31/12/2018", validation_start_date="01/01/2019", validation_end_date="31/12/2021", test_start_date="01/01/2019", test_end_date="31/12/2021", device="cuda:0", validate_every=100, validate_n_random_basins=1, metrics=["NSE", "KGE"], head="regression", output_activation="linear", output_dropout=0.4, optimizer="Adam", loss="NSE", learning_rate={0: 1e-3, 3: 5e-4}, batch_size=256, epochs=5, clip_gradient_norm=1, predict_last_n=1, seq_length=365, num_workers=4, log_interval=50, log_tensorboard=False, log_n_figures=0, save_weights_every=5, save_validation_results=False, dataset="generic", data_dir=data_dir, dynamic_inputs=DYNAMIC, target_variables=["qobs_mm"], clip_targets_to_zero=["qobs_mm"], static_attributes=STATIC, seed=1)
        cfg.update(variant)
        (out / f"{name}.yml").write_text("\n".join(f"{k}: {yaml_value(v)}" for k, v in cfg.items()) + "\n", encoding="utf-8")
    print(f"{len(VARIANTS)} configurations dans {out}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
