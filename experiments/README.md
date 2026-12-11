# Reproducible research experiments

Production code is in `src/bip324_traffic_ml`, not these scripts. Each dated
campaign records its own split, sources, representation and output paths. Relative
locations are preserved because historical artifacts cite them. Reading this
index or importing the production CLI never launches an experiment.

Current reference: **varied-delay-20261207**, an offline mixed-domain XGBoost update.
The CNN, causal classifiers and progressive decisions have separate older scopes;
do not label their metrics as updated just because new data was collected.

To repeat an experiment, read its README and inspect its frozen plan first. Existing
outputs are normally refused. Use explicit new output destinations for new runs;
never delete original results merely to make a script accept its default path.
Some resource replays and model fits are long-running and are always opt-in.

- [varied-delay-20261207](varied-delay-20261207/README.md)
- [timing-sensitivity-20261126](timing-sensitivity-20261126/README.md)
- [temporal_cnn](temporal_cnn/README.md)
- [steady-update-20261124](steady-update-20261124/README.md)
- [regularization-20261126](regularization-20261126/README.md)
- [progressive-detection-20261125](progressive-detection-20261125/README.md)
- [online-resources-20261125](online-resources-20261125/README.md)
- [mainnet-timing-20261109](mainnet-timing-20261109/README.md)
- [inference-resources-20261125](inference-resources-20261125/README.md)
- [handshake-dependence-20261121](handshake-dependence-20261121/README.md)
