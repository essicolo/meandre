# meandre

> Research prototype, not yet an operational tool. `main` is a periodic snapshot of the development branch. The reference model since 16 December 2026 is the per-reach graph model described below; the differentiable port of Hydrotel remains in the package.

meandre is a differentiable hydrological model of Quebec written in PyTorch. Every river reach carries its own water stores, and the network routes their outflow to the gauging stations. The parameters of each reach come from its landscape attributes and its position, never from a calibration per gauged basin, so the model runs on ungauged reaches.

## Two models in one repository

The reference model is a graph of reaches with conservative water stores. Each reach holds snow, eight water cells and an aquifer. A small recurrent network (GRU, 16 units) is shared by all reaches. It reads the weather of the day, the attributes of the reach and the level of each store, and returns only fractions. Each flux is a fraction of the store it leaves, so no store becomes negative and the water balance closes by construction. Evapotranspiration never exceeds the potential evapotranspiration.

```mermaid
flowchart TB
    W["Weather<br/>raw CaSR v3.2"] --> GRU
    A["Reach attributes<br/>and position"] --> P["Parameter network<br/>no per-basin vector"]
    P --> GRU["GRU<br/>shared by all reaches"]
    GRU -- "fractions only" --> R
    subgraph R["Water stores of each reach"]
        direction LR
        S["Snow"] --> C["8 water cells<br/>mass-conserving LSTM"] --> G["Aquifer<br/>dS/dt = −c S^n"]
    end
    C --> ET["Evapotranspiration"]
    C --> Q["Quick flow"]
    G --> B["Baseflow"]
    Q --> RT["Routing on the river graph<br/>learned celerity, lakes,<br/>withdrawals and returns"]
    B --> RT
    RT --> O["Discharge at every reach<br/>+ quantile head"]
```

- The water cells follow the mass-conserving LSTM of Hoedt et al. (2021). They replace a fixed soil structure. Rain and melt are shared among the cells and water moves between them. Each cell then releases a fraction of its water to the river, to evapotranspiration or to the aquifer.
- The aquifer drains as dS/dt = −c S^n, with n = 2 (Dupuit-Boussinesq). Its rate c comes from the reach attributes and does not vary in time. After a dry spell, river flow can only come from this store, and a constant pumping lowers baseflow by the same amount.
- Withdrawals and returns are imposed per reach, from surface water or from the aquifer. Pumping that the local aquifer cannot supply is taken from the river.
- The loss combines streamflow with three auxiliary targets: NEISIM snow water equivalent, recession times of dry summer days, and the share of summer storm rain that runs off.

The second model is a line-by-line port of Hydrotel C++ 4.3.6 (INRS-ETE), validated to the decimal against the compiled binary. It covers snow, soil frost, Penman evapotranspiration, a three-layer soil, wetlands and an aquifer. A neural field predicts its 30 parameters per reach. It was the provincial model until December 2026 and is still used to test physical processes one at a time.

See [`docs/architecture.md`](docs/architecture.md) for both models at the module level.

## Results on 2022-2024

The reference model was trained on 2001-2018 at 169 stations and its epoch was selected on 2019-2021. The years 2022-2024 were used neither for training nor for selection, and were read once, on 17 December 2026. The table compares models on the 126 stations where every series is complete.

The loss is the one used for training and selection. It has seven terms, grouped as peak flows, low flows (summer low flow and baseflow support), timing, volume and day-to-day variations. Lower is better and 0 is a perfect fit. Ratios are simulated over observed, medians over stations, so 1 is exact.

| Model, 2022-2024, 126 stations | Median loss | Median KGE | Summer 7-day low flow | Annual maximum flow | Volume |
|---|---|---|---|---|---|
| Per-reach graph model (reference) | 0.95 | 0.81 | 0.87 | 0.87 | 0.89 |
| Graph model with one vector per gauged basin (10 December) | 0.89 | 0.82 | 0.91 | 0.87 | 0.91 |
| GRU without physics, mean of three seeds | 0.92 | 0.82 | 1.02 | 0.86 | 0.93 |
| Hydrotel port, provincial model (6 December) | 1.52 | 0.74 | 1.02 | 0.90 | 0.92 |
| Hydrotel, mean of the six operational calibrations | 1.25 | 0.76 | 0.95 | 0.80 | 0.96 |
| Hydrotel, best of the six calibrations (MG24HK) | 1.31 | 0.73 | 1.12 | 0.94 | 1.00 |

For the reference model, the KGE per station has an interquartile range of 0.74 to 0.85, and 99 % of the stations are above 0.5. Its loss is lower than that of the mean of the six Hydrotel calibrations at 78 % of the stations. The version with one vector per gauged basin fits these stations better, since they all served in training. It transfers worse to stations never seen. It is unknown whether the Hydrotel calibrations saw 2022-2024.

On stations never seen, the test is a fold of 25 stations removed from training, judged on 2019-2021. The per-reach model trained without them reaches a median loss of 1.08, against 1.42 for a GRU trained without them, and does better at 16 of the 25 stations. In the same test, removing the per-basin vectors improved 18 of the 25 stations.

The quantile head is fitted on 2001-2018 with the simulated discharge frozen, and its median is the simulated discharge. On 2022-2024, at 144 stations over measured days:

| Nominal interval | Share of observations inside |
|---|---|
| 50 % | 47 % |
| 80 % | 76 % |
| 90 % | 86 % |

The 90 % interval covers 84 % of the observations from December to March, and 87 % from April to June and from July to November. Its median width is 1.4 times the simulated discharge.

## Forcing

The model is forced by raw CaSR v3.2 (ECCC), with no correction. Hydrotel's soil calibration compensates the biases of its own kriged weather, so it is not imported. meandre learns soil and evapotranspiration on the forcing it actually receives. Weather preprocessing is a separate task, outside this repository.

## Repository layout

```
meandre/
  data/         basin caches (DuckDB), PHYSITEL loader, forcing, MODIS, GRACE,
                snow, groundwater levels, withdrawals, soil texture
  spatial/      parameter field of the Hydrotel port, Fourier encoding
  vertical/     gated_stores.py (cells of the graph model), HydrotelColumn and its processes
  routing/      river graph, Muskingum-Cunge operator, travel-time routing, lakes, withdrawals
  training/     trainer and loss terms of the Hydrotel port
  utils/        state, metrics, quantile head, declared settings
  hydrotel/     ports of the Hydrotel C++ physics, validated per unit against the binary
  run/          pilot of the Hydrotel port (python -m meandre run <recipe>)
  model.py      HydroModel, the Hydrotel port
experiments/
  graph-gru/    training, evaluation and analysis scripts of the graph model, and its recipes
                (reference: reference-per-reach-2026-12-16.toml)
  registre_hypotheses.md, registre_index.md   hypothesis register, in French
docs/           architecture, basin database schema
tests/          unit tests, mirroring meandre/
```

## Quickstart

```bash
uv sync

# Graph model: extract the Quebec domain once, then train (20 epochs, 40 to 80 min on an 8 GB GPU)
python experiments/graph-gru/extract_domain.py <data dir> --region quebec
python experiments/graph-gru/train_graph.py experiments/graph-gru/reference-per-reach-2026-12-16.toml <out dir> --fold all --data-root <data dir>

# Replay a trained graph model without training
python experiments/graph-gru/train_graph.py <recipe.toml> <out dir> --epochs 0 --resume <model.pt> --data-root <data dir>

# Hydrotel port: forward pass on a checkpoint, no training
python -m meandre run .runs/quebec/recipe.toml --region quebec --epochs 0 --warm-from <checkpoint.pt>

# Tests
pytest tests/ -x -q
```

Data paths are read from the recipe (`[data] root`) and from `MEANDRE_DATA` and related variables (`meandre/utils/paths.py`).

## Configuration

A model is defined by a TOML file, never by environment variables or code constants. The graph model reads every value from its configuration file, with keys in English and comments in French. For the Hydrotel port, every setting is declared once in `meandre/utils/settings.py`. Each declaration gives the key in the file, a legacy environment alias, a default and a role. An unknown key in a declared section stops the run. Each checkpoint of the Hydrotel port writes the configuration that produced it to `<name>.recette.toml`, readable without torch.

## Design rules

- Answer a question with the shortest test that can answer it, such as a forward pass, a water balance audit or a gradient probe, before any training.
- Judge models on the same loss, over the same period, station by station, on years never used for training or selection.
- Keep a model per reach: no parameter attached to a gauged basin or to a grid cell.
- Judge auxiliary observations on what they make identifiable, such as the agreement between seeds, not on the KGE they bring.
- Validate any ported physics against its C++ reference on the smallest unit before integrating it.

## Known limitations

- Summer is too dry in the reference model: volume is 0.89 of the observed, the summer 7-day low flow 0.87. Water is missing from June to August and in excess in autumn.
- The total water storage of the model is lowest from June to August, while GRACE gravimetry places the minimum in September.
- Annual maximum flows are underestimated by about 13 %.
- Regulated rivers carry the signature of reservoir operations, which are not modelled.
- GPU computations are not bit-reproducible, and the reference is a single declared seed.

## Context

Builds on Hydrotel (Fortin et al., INRS-ETE, C++ 4.3.6), on the mass-conserving LSTM (Hoedt et al., 2021) and on the literature on hybrid neural and physical models. Forcing: CaSR v3.2 (ECCC). Auxiliary observations: NEISIM snow water equivalent (Gouvernement du Québec), MOD16A2GF evapotranspiration, GRACE mascons, groundwater levels from the provincial monitoring network. License: GNU GPL v3.
