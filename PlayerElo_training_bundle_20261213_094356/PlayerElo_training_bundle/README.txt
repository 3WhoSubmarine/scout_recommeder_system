PlayerElo training bundle

Contents
- playerelo/train_linear_models.py: combined OLS transfer-fit and 11-position squad-gap trainer.
- Supporting modules: train_models.py, train_position_models.py, train_pooled_positions.py, build_position_training.py, position_coverage.py.
- PlayerElo_data/derived/big5_transfer_fit_train.csv: transfer-fit training table.
- PlayerElo_data/derived/positions_coverage/squad_gap.csv: squad-gap training table.
- PlayerElo_data/models/run_linear_20261110T154007637073Z/: saved model artifacts, test predictions and metrics from that run.

Run from the PlayerElo_training_bundle directory after extracting:
python "New folder/playerelo/train_linear_models.py" --execute-training

The transfer-fit model is ordinary least squares trained to reproduce PlayerElo's current snapshot label_score. The trainer fits on train + validation and evaluates on the held-out test split. This is not a model trained directly on realized transfer success.
