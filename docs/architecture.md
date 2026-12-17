# Meandre: Model Architecture

Updated 2026-12-17. The first section describes the reference model since 16 December 2026, a graph of reaches with conservative water stores. Part 1 describes the differentiable port of Hydrotel, the provincial model frozen in October 2026. Part 2 describes the target architecture decided on 2026-10-26 for the Hydrotel port. It reorganises that model around a domain contract so that it can be driven from a single configuration file and applied outside Quebec.

## The reference model: a graph of reaches with conservative stores

Code: `meandre/vertical/gated_stores.py` for the cell of a reach, `experiments/graph-gru/train_graph.py` for the graph, the loss and training. Configuration: `experiments/graph-gru/reference-per-reach-2026-12-16.toml`.

```mermaid
flowchart LR
    Met["<b>Weather</b><br/>raw CaSR v3.2, PET"]:::input
    Att["<b>Reach attributes</b><br/>land cover and texture (ilr), slope, lakes<br/>+ Fourier encoding of position"]:::input
    Att --> Stat["<b>Parameter network</b><br/>capacities, aquifer rate, gate shapes,<br/>celerity, one vector per reach"]:::neural
    Met --> GRU["<b>GRU, 16 units</b><br/>shared by all reaches,<br/>reads forcing, vector and store levels"]:::neural
    Stat --> GRU
    subgraph Cell["Water stores of one reach (mm over land)"]
        direction TB
        Snow["<b>Snow</b>"]:::physics
        Cells["<b>8 water cells</b><br/>mass-conserving LSTM"]:::physics
        Aq["<b>Aquifer</b><br/>dS/dt = −c S^n"]:::physics
        Snow --> Cells --> Aq
    end
    GRU -- "fractions only" --> Cell
    Cell --> Route["<b>Routing on the graph</b><br/>travel time per reach, learned celerity,<br/>lakes, withdrawals and returns"]:::physics
    Route --> Q["<b>Q_sim at stations</b><br/>+ seasonal quantile head"]:::output
    classDef input fill:#eef,stroke:#669
    classDef neural fill:#fee,stroke:#966
    classDef physics fill:#efe,stroke:#696
    classDef output fill:#ffe,stroke:#996
```

### Water stores of a reach

Each reach holds snow, K = 8 water cells and an aquifer, in millimetres over the land area of the reach. The daily fluxes are fractions of the store they leave, so no store becomes negative and the water balance closes by construction.

- Precipitation splits into snow and rain by a gate that decreases with air temperature; snow melts by a gate that increases with it.
- Rain and melt are shared among the cells by a softmax. Water moves between cells through a row-stochastic matrix, following the mass-conserving LSTM of Hoedt et al. (2021). Each cell releases a sigmoid fraction of its water, shared by a softmax between the river, evapotranspiration and recharge of the aquifer.
- Total evapotranspiration is bounded by the potential evapotranspiration; the excess returns to the cells it came from.
- The aquifer drains as dS/dt = −c S^n with n = 2, solved exactly over one day, so the step is stable for any storage. The rate c comes from the attributes of the reach, within a factor bounded in the configuration around a common value. No gate acts on the aquifer: after a dry spell, river flow can only come from it.
- Groundwater pumping is taken from the aquifer while it holds water; the deficit is taken from the river of the reach.

### Recurrent network and parameter network

The GRU is the same for every reach. It advances day by day inside the loop of the stores, so its hidden state and the stores form together the state of the reach. It reads the forcing of the day, a vector derived from the attributes of the reach and the level of each store, and returns only gate terms. It never carries water.

The parameter network reads the attributes and the Fourier encoding of the position. It returns that vector, the capacities, the aquifer rate and the shape of the gates that read a store level. These shapes are sums of sigmoids with positive weights, so a gate that reads a store can only increase with its filling. The reference model has no vector attached to a gauged basin (`basin_codes = false`): every parameter of a reach comes from its own attributes and position.

### Routing

The lateral outflow of each reach is routed along the river graph in topological order. Each reach is a daily reservoir whose mean delay is its length divided by a celerity. The celerity of each reach is learned within a factor of four around 0.7 m/s. Routed lakes have their own storage-outflow relation; withdrawals and returns are imposed per reach from the provincial records.

### Loss and training

The loss sums the seven streamflow terms of the training stations, grouped as peak flows, low flows, timing, volume and day-to-day variations. It adds three auxiliary targets: NEISIM snow water equivalent from November to May, recession times of dry summer days, and the share of summer storm rain that runs off. Training runs on one-year windows, one optimisation step per window, with the state carried from one window to the next without gradient. The sensitivity of the cell state to the aquifer rate is carried across windows, so that the slow store receives a gradient from its delayed effect. Before training and before every forward pass, 20 passes over the year 2000 bring the aquifer to equilibrium with the withdrawals.

The reference was trained for 20 epochs on 2001-2018, with the epoch chosen on 2019-2021 and the years 2022-2024 kept for evaluation. A quantile head is then fitted with the simulated discharge frozen: six quantiles around the simulated discharge, which stays the median.

### Cost

The day loop is sequential and bound by kernel launches, so a larger GPU barely shortens an epoch. An epoch takes 2 to 4 minutes on an 8 GB GPU for the reaches upstream of the 169 stations. Several runs in parallel are the only way to shorten a set of experiments.

## Part 1: the Hydrotel port, as frozen in October 2026

```mermaid
flowchart LR
    Met["<b>Weather</b><br/>raw CaSR v3.2 reanalysis<br/>P, Tmin, Tmax, radiation, wind, humidity"]:::input
    Pay["<b>Landscape</b><br/>attributes per reach<br/>(land cover, soil texture, slope, lakes)"]:::input
    Net["<b>River network</b><br/>27 834 reaches, lakes"]:::input
    Qobs["<b>Observations</b><br/>gauged discharge<br/>+ satellite ET"]:::input

    Pay --> SE["<b>Spatial parameter field</b><br/>coordinate network (Fourier features)<br/>→ 30 physical parameters / reach"]:::neural
    Met --> VC

    subgraph VC["Vertical physics (faithful Hydrotel clone + additions)"]
        direction TB
        Snow["<b>Snowpack</b><br/>modified degree-day, wet-bulb<br/>rain/snow partition"]:::physics
        Frost["<b>Soil frost</b>"]:::physics
        ETm["<b>Potential evapotranspiration</b><br/>Penman-Monteith with snow cover"]:::physics
        Sol["<b>Soil</b><br/>3-layer water balance,<br/>validated to the decimal vs Hydrotel C++"]:::physics
        Aqu["<b>Wetlands and unconfined aquifer</b>"]:::physics
        Snow --> Frost --> ETm --> Sol --> Aqu
    end

    SE --> VC
    VC --> Lat["<b>Lateral inflow per reach</b>"]:::flow
    Net --> Route
    Lat --> Route

    subgraph Route["Routing"]
        direction TB
        Musk["<b>Channel: Muskingum-Cunge</b><br/>solved as one linear operator"]:::routing
        Lake["<b>Lakes</b>: learned storage-outflow"]:::routing
    end

    Route --> Qsim["<b>Simulated discharge</b> Q(t, reach)"]:::output
    Qsim --> QH["<b>Quantile head</b><br/>6 quantiles as offsets from the median;<br/>median untouched, so deterministic<br/>skill is preserved"]:::neural
    QH --> Qint["Predictive intervals"]:::output

    Qsim --> Loss["<b>Loss</b><br/>KGE + volume bias + log errors<br/>+ low-flow terms + satellite ET"]:::loss
    Qobs --> Loss

    classDef input fill:#d5e8d4,stroke:#82b366
    classDef neural fill:#e1d5e7,stroke:#9673a6
    classDef physics fill:#b3d9ff,stroke:#6c8ebf
    classDef flow fill:#dae8fc,stroke:#6c8ebf
    classDef routing fill:#ffe6cc,stroke:#d79b00
    classDef output fill:#fff2cc,stroke:#d6b656
    classDef loss fill:#f8cecc,stroke:#b85450
```

### One domain for the province

The 15 PHYSITEL territories are loaded as a single domain of 27 834 reaches and trained together. A single parameter field covers the province, so neighbouring reaches on either side of a territorial boundary cannot receive unrelated parameters. Territories survive only as a reporting unit. On an 8 GB GPU the province fits by computing the gradient in segments (`[compute] gradient_segments`) and by splitting each routing level into independent basins (`[compute] operator_block`).

### Spatial parameter field (`meandre/spatial/field_network.py`)

A small MLP maps longitude, latitude and landscape attributes to the 30 physical parameters of each reach (43 until 2026-11-07, when thirteen outputs that no computation read were removed). Coordinates go through Fourier positional encoding after an isotropic map projection; raw degrees made the field anisotropic and collapsed it to near-uniform values. Sigmoid or softplus bounds keep each parameter in its physical range.

* Saturated conductivity of each soil layer is bounded per reach within a factor of 3 of the value given by the mapped soil texture (SIIGSOL, PHYSITEL as fallback). The field adjusts conductivity but cannot invert the pedology.
* Field capacity is derived from the retention curve at -33 kPa instead of being learned beside it.
* A prior pulls the mean of each parameter toward literature defaults (Rawls soil hydraulics, Hock melt rates, FAO-56) and leaves the spatial variation free.
* Per-reach latent codes exist in the code but are off in the provincial model, because they do not transfer to ungauged reaches.

`init_from_literature()` biases the output layer so that training starts from physically plausible values.

Known limitation (measured 2026-10-25): in the frozen model, porosity sits at its upper bound on 66 to 81 % of reaches and the thicknesses of layers 2 and 3 at their lower bound on 84 to 89 %. A saturated sigmoid has no gradient, so the field cannot leave a bound, and moving a bound remaps every reach at once. Two declared settings mitigate this without changing frozen results: a gradient floor on selected outputs (`[spatial] gradient_floor`) and an extension below the lower bound that preserves the starting values (`[spatial] extend_below`). The structural fix is Part 2, step 3.

### Vertical physics (`meandre/vertical/hydrotel_column.py` + `meandre/hydrotel/`)

The column is a line-by-line port of the Hydrotel C++ source, version 4.3.6. Each ported piece was validated against the compiled binary on every computational unit before use. The 3-layer soil balance and the Linacre evapotranspiration match the C++ to the decimal over thousands of units and several years. Where meandre differs from Hydrotel, the difference is a documented option.

* Snowpack: modified degree-day melt. Rain and snow are partitioned at a wet-bulb temperature of -0.8 °C, and melt rates follow a seasonal amplitude.
* Soil frost: Rankinen scheme, with snow insulation. The frost gate on infiltration has a declared amplitude (`[column] frozen_gate_amplitude`, 1 reproduces Hydrotel).
* Potential evapotranspiration: Penman-Monteith, accounting for snow cover; transpiration is reduced in cold soil. Canopy phenology follows day length and degree-days; the agricultural class may receive its own calendar (`[phenology] params_agri`).
* Soil: three layers with the BV3C scheme, solved by a linearly implicit step that keeps the gradient bounded. Conductivity is corrected for water viscosity with the Vogel law, referenced to 5 °C. A share (θ1/θs1)^8 of the inflow runs off as saturation excess. Soil processes are declared per layer in the TOML `[soil]` section, from a catalogue with Raven's names.
* Groundwater: an unconfined aquifer whose state is the water-table depth, with a Dupuit-Boussinesq outflow (exponent 2) and extraction from the saturated zone.
* Open water evaporates the deficit between potential evaporation and the day's inflow, so lakes outside the routing network also evaporate in dry weather.
* The wetland exchange conserves mass. Hydrotel's formulation, which loses about 1 % of precipitation, remains available as an option.

### Routing (`meandre/routing/`)

Hydrotel routes water with a kinematic wave over the hillslope and a modified kinematic wave in the channel. meandre uses Muskingum-Cunge in the channel, with travel time K and weighting x learned per reach (K bounded from 4 to 48 hours, x from 0.01 to 0.49). Once K and x are fixed, routing is linear in the inflows, so the whole simulation is solved as one triangular linear system instead of a day-by-day loop. This gives identical results and exact gradients.

Lakes have a learned storage-outflow relation; removing them costs about 0.2 KGE on lake-rich basins. Water withdrawals from the io-eau inventory are injected per reach.

### Probabilistic head (`meandre/utils/quantile_head.py`)

Six quantiles, from 5 % to 95 %, are predicted as multiplicative offsets from the simulated discharge, which remains the median. The head is trained with the pinball loss on a frozen backbone (`ETL_QUANTILE=1`). The deterministic skill is preserved by construction, and only the interval widths are learned. Calibration is judged on 2022-2024 by the share of observations below each quantile and the coverage of the 50, 80 and 90 % intervals.

### Losses (`meandre/training/loss.py`)

The provincial model minimises, per station and on the continuous series:

* KGE (weight 1), volume bias (0.5), squared error on log flows (0.3);
* a low-flow term (1) and the low end of the flow duration curve (1);
* day-to-day flow variations (0.5);
* MOD16 evapotranspiration, centred per reach and down-weighted under snow (0.4);
* the parameter prior described above.

Terms that compare statistics use the absolute deviation, never the square, so that small errors still produce a first-order gradient.

### Training (`meandre/training/trainer.py`)

Training runs on 2001-2018 and selects on 2019-2021. Evaluation uses 2022-2024, never seen in training or selection. The state is detached every 90-day chunk, with one optimisation step per chunk, at a constant learning rate of 2e-4 without warm-up. Training stops after eight epochs without improvement on the validation loss. On two trainings from scratch, the last epoch did better than the validation-selected one on 2022-2024, so the frozen model uses the last epoch. A fine-tuning restarted from the same checkpoint is deterministic: the seed changes nothing.

### Configuration

A model is defined by a TOML file. Every setting of the package and the pilot is declared once in `meandre/utils/settings.py` (95 settings on 2026-10-26): its key in the file, a legacy environment alias, a default and a role. An alias set in the environment takes precedence over the file, and the file over the default; an unknown key in a declared section stops the run. The frozen provincial model is `experiments/archive/config/modele-provincial-2026-10.toml`. Every checkpoint writes the configuration that produced it to `<name>.recette.toml`, readable without torch. The `[recette]` section and the `.recette.toml` name are legacy; Part 2 renames them to `recipe`.

### Why the soil is learned, not borrowed from Hydrotel

The operational reference is an ensemble of six calibrations of the same Hydrotel physics, whose regional rankings are mutually inconsistent. Their soil calibration compensates the biases of Hydrotel's own kriged weather. On the same code with zero training, it gives a KGE of 0.78 with that weather and 0.59 with a CaSR forcing on the Outaouais territory. meandre is forced by raw CaSR, so it learns soil and evapotranspiration on that forcing instead of importing a calibration made for another one.

## Part 2: target architecture (decided 2026-10-26)

### Why

The model is hard to drive because four things that should be separate are mixed: knowledge of the world (network, attributes, forcing, observations), physics, learning, and launching. The pilot `meandre/run/pilot.py` is 2 400 lines and reads 95 settings; the loaders in `meandre/data` know about PHYSITEL, Hydrotel calibrations and Quebec territories; the field encodes bounds that are in fact calibration choices. The question "what is this parameter and why" has no single place where it is answered. Three consequences were measured in October 2026:

* Under-identification. The field produces 43 parameters per reach; discharge identifies a few combinations, and ten fields have zero sensitivity. Any physical correction imposed on one process is undone by compensation in another (winter precipitation excess compensated by an empty summer; an agricultural phenology calendar, right against MOD16, erased by fine-tuning; a surface permeability divided by three, cancelled by the field).
* Hidden calibration in bounds. Two thirds of the reaches sit on a bound without gradient, and a bound change remaps every reach.
* Fragile data chain. The attribute table of the field differed between two machines for six weeks (distance to outlet wrong on one of them) without any check reporting it.

### Principle

The model knows neither PHYSITEL, nor Quebec, nor a machine. It knows a domain, defined by a contract, and a recipe, which says everything else.

```mermaid
flowchart LR
    subgraph Adapters["Adapters (one per data landscape)"]
        A1["physitel (Quebec)"]
        A2["hydrosheds (generic fallback)"]
        A3["ontario (planned)"]
    end
    Adapters --> Dom["<b>Domain</b><br/>network, attributes, forcing, observations<br/>normalised names and units, provenance, fingerprints"]
    Dom --> Pri["<b>Priors</b><br/>attributes → centre and spread<br/>of each physical parameter"]
    Pri --> Field["<b>Field</b><br/>learns a penalised deviation<br/>from the prior"]
    Field --> Phys["<b>Physics</b><br/>Hydrotel clone + process catalogue"]
    Dom --> Phys
    Phys --> Route["<b>Routing</b>"]
    Route --> Obs["<b>Observation operators</b><br/>discharge, ET, SWE, wells, TWS<br/>each with its comparison mode"]
    Dom --> Obs
    Obs --> Train["<b>Staged training</b>"]
    Recipe["<b>recipe.toml</b>"] -.defines.-> Dom
    Recipe -.-> Pri
    Recipe -.-> Phys
    Recipe -.-> Obs
    Recipe -.-> Train
```

### Layers

1. Domain (`meandre/domain/`). The river network (reaches, topology, lengths, slopes, areas, lakes), per-reach attributes under normalised names and units, the forcing series, the observations. Each piece carries its provenance (source, version, date) and a fingerprint of the file it came from. Validation rejects a domain whose network is not a forest, whose attributes have missing units, or whose fingerprints differ from the recipe's. This is the only object the physics and the learning see.
2. Adapters (`meandre/adapters/<landscape>/`). Each adapter turns its sources into a domain store. `physitel` reads the Quebec platforms and everything specific to Quebec moves with it: PHYSITEL readers, Hydrotel calibration loaders, NEISIM, RSESQ wells, io-eau withdrawals, SIIGSOL, SIGEOM, the ecoforestry map, the notion of territory. `hydrosheds` builds a domain from HydroSHEDS, HydroRIVERS and HydroLAKES, available everywhere, as the generic fallback. The adapter is the only place where a data landscape is named.
3. Priors (`meandre/priors/`). A declared catalogue turns attributes into a central value and a spread for each physical parameter: pedotransfer on texture for porosity, field capacity, wilting point and conductivity; deposit thickness or depth to bedrock for layer thicknesses; drainage class for the percolation ceiling; land cover and MODIS for crop coefficient, interception and phenology; recession signatures of gauged discharge for the groundwater exponent and time constants, transferred to reaches. Computed once per domain and stored with it. Parameters that no observation identifies are fixed at their prior.
4. Physics (`meandre/hydrotel/`, `meandre/vertical/`). Unchanged. The soil process catalogue stays declarative.
5. Field (`meandre/field/`, today `meandre/spatial/`). Learns a deviation from the prior for the parameters that discharge and the auxiliary observations identify. No hard sigmoid bounds: the penalty grows with the deviation divided by the prior's spread, so a bound never captures a value silently, and a prior change does not remap the field.
6. Observation operators (`meandre/observations/`). Each observable is declared with how the model produces it, its comparison mode (level, centred, shape), its weight and its source. Discharge is one observable among others.
7. Staged training (`meandre/training/`). Each process is first fitted against its own observation (snow against SWE products, evapotranspiration against MOD16, the water table against wells), then all against discharge. A mechanism anchored this way is not undone silently.
8. Entry point. `meandre run recipe.toml`, `meandre eval`, `meandre probe`. The recipe names the domain, the priors, the physics, the observables, the training and the evaluation. The environment carries only machine paths (`MEANDRE_DATA` and relatives). Every run writes `recipe.toml` next to its checkpoint, with the fingerprints of its inputs; a later run on different inputs is refused unless told otherwise.

### What does not change

The validated Hydrotel physics, the operator routing, the positional encoding of the field, the declared settings and the loss terms. The envelope is rebuilt around the engine. Each step is verified by a forward pass identical to the frozen provincial model before the next step starts, with the full test suite.

### The river network

PHYSITEL is a strength in Quebec: validated topology, lakes, wetlands. Outside Quebec it does not exist. HydroSHEDS, HydroRIVERS and HydroLAKES exist everywhere and are coarser; they handle the lakes of the Shield less well. No network builder from a digital elevation model is planned: it is a project of its own. The domain contract accepts several network sources, and the `hydrosheds` adapter serves as the fallback everywhere.

### Steps and acceptance criteria

| step | what changes | accepted when |
|---|---|---|
| 1. Domain contract (done 2026-10-26) | `meandre/domain/` (vocabulary, manifest, validated `Domain`); `meandre/adapters/physitel/` assembles the Quebec domain from the existing bases; the recipe captures the manifest and `load` reports a changed input file; `recette` renamed `recipe` | forward pass of the frozen model identical to the bit on Montérégie (loss 1.5017); 515 tests pass |
| 2. Quebec out of the core (done 2026-10-26 for a single territory) | PHYSITEL readers, Hydrotel calibrations, NEISIM, RSESQ, CEHQ and SIIGSOL readers move to `meandre/adapters/physitel/`; the adapter also delivers land cover, phenology, lake geometry, texture conductivity, drainage class, groundwater conductivity and the hillslope kernel as domain pieces, and the pilot reads them from the domain instead of files | no module of the core imports a Quebec source; forward pass identical to the bit on Montérégie. The province path (`domain_data.py`, several territories in one domain) takes the same pieces from the territory domains, restricted to the loaded reaches and concatenated; short forward pass on Labrador and Côte-Nord C identical to the bit (2026-10-26) |
| 3. Priors and field in deviation (mechanism done 2026-10-26) | `meandre/priors/` computes a centre and a log spread per reach for porosity, field capacity and wilting point fractions, conductivities (Saxton-Rawls on the texture of each layer, loam as fallback) and the layer thicknesses (deep layer from the Quaternary deposit thickness); the field outputs centre × exp(sigma × z) and `[training] w_deviation_prior` penalises the mean of z²; `adopt_priors` sets per-reach offsets so that a loaded model keeps its values; centres and offsets are persistent buffers carried by the checkpoint; `[spatial] priors = true` turns it on | forward pass of the frozen model with priors adopted: loss and median KGE identical to four decimals on Montérégie (1.5017, 0.5334), discharge within 0.1 % (single-precision round trip). Fine-tunings under two penalty weights queued on Ubuntu |
| 4. Observables and staged training (declaration done 2026-10-26) | `meandre/observations/` catalogues each observable (domain observation, compared diagnostic, admitted modes, loss weight); `[observations.<name>]` sections are translated and checked before settings resolve, and a declared observable the domain lacks stops the run. Staged training is still open | a declaration equivalent to the frozen model reproduces its loss and training sections exactly (test) |
| 5. Generality | an `ontario` or `hydrosheds` domain built from open sources (HYDAT, CaSR, HydroSHEDS, Soil Landscapes of Canada, NALCMS, depth to bedrock, MOD16, GRACE, CanSWE) | the recipe runs unchanged on that domain and produces a per-station table |

### Open decisions

* The exact schema of the domain store (DuckDB for tables and zarr for series are the current choices, and can stay).
* Which parameters are centred first: porosity, field capacity, wilting point and the layer thicknesses, where the data exist, then conductivity.
* Whether the hillslope unit hydrograph and the Hydrotel regional anchors, unused by the provincial model, are kept in the `physitel` adapter or retired.

## Retired modules (kept for checkpoint compatibility, inactive)

* GRU temporal encoder, residual corrector, parameter noise, Concrete Dropout, heteroscedastic sigma head, mixture head, contextual quantile head, travel-time attention: removed from the package on 2026-10-23; their checkpoint keys are filtered at load time.
* Hillslope unit hydrograph and regional anchors on Hydrotel calibrations, available but unused in the provincial model.
