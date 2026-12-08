# Methodology and reproducibility

The deployed HDF5 model configuration contains an input shape of `(None, 32, 1)`, an LSTM with 64 units returning sequences, Dropout(0.2), an LSTM with 64 units, Dropout(0.2) and a one-unit sigmoid Dense output. The stored primary artifact uses Keras-style `batch_shape` serialization. Its compatibility with the declared TensorFlow 2.12 runtime was not established.

The application transposes an uploaded `Data` matrix, fits StandardScaler on that recording, cuts non-overlapping 32-point windows, reshapes to include channels and averages across channels. The resulting sequence reaches the model; mean prediction above 0.5 yields the displayed stress label. At least five channels are needed for the current waveform plotting loop. The code does not enforce a complete input schema before processing.

The notebook also explores Fp1/Fp2 Welch-band features using delta through gamma ranges. That exploratory path is separate from the deployed preprocessing. Later notebook cells train recurrent models on time rows reshaped as channel sequences, with scaling before the split and reused model state across validation folds. Another cell trains on all combined rows. Saved scores cannot be read as independent subject-held-out clinical validation.

The notebook is preserved byte for byte. No retraining, new validation score or new human-subject analysis was performed. Raw .mat subject recordings are withheld from the publishing tree. Dataset consent, original data terms and upstream code licensing remain unresolved.

The application automatically sends aggregate score, segment count, channel count and prediction variation to Gemini after analysis. The six emotion panels and displayed confidence are formulas, not separately validated inference models. The local app and its remote prose must not be presented as a diagnostic instrument.
